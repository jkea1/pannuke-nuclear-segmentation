import torch
from tqdm import tqdm

from .losses import compute_hovernet_loss


def segmentation_metrics(np_confusion, tp_confusion):
    """Compute metrics from dataset-wide pixel confusion matrices."""
    np_cm = np_confusion.double()
    tp_cm = tp_confusion.double()

    # NP foreground Dice.
    intersection = np_cm[1, 1]
    denominator = np_cm[1, :].sum() + np_cm[:, 1].sum()

    np_dice = (
        (2 * intersection / denominator).item()
        if denominator.item() > 0
        else 1.0
    )

    # TP pixel accuracy, including background.
    pixel_accuracy = (
        tp_cm.diag().sum() / tp_cm.sum().clamp_min(1)
    ).item()

    # TP F1 for the five nucleus classes, excluding background
    # from the macro average. False positives on background still count.
    true_positive = tp_cm.diag()[1:]
    actual_count = tp_cm.sum(dim=1)[1:]
    predicted_count = tp_cm.sum(dim=0)[1:]
    f1_denominator = actual_count + predicted_count

    # Classes absent from both truth and prediction receive F1 = 0.
    per_class_f1 = (
        2 * true_positive / f1_denominator.clamp_min(1)
    )

    return {
        "np_dice_score": np_dice,
        "tp_pixel_accuracy": pixel_accuracy,
        "tp_macro_f1": per_class_f1.mean().item(),
    }


def run_epoch(
    model,
    loader,
    device,
    *,
    optimizer=None,
    scaler=None,
    amp=False,
    epoch=1,
):
    """Run one training or validation epoch."""
    training = optimizer is not None
    model.train(training)

    if training and scaler is None:
        raise ValueError("Training requires a GradScaler.")

    totals = {}
    sample_count = 0
    skipped_updates = 0

    if not training:
        np_confusion = torch.zeros(
            (2, 2), dtype=torch.int64, device=device
        )
        tp_confusion = torch.zeros(
            (6, 6), dtype=torch.int64, device=device
        )

    phase = "Train" if training else "Val"

    with tqdm(
        loader,
        desc=f"{phase} epoch {epoch}",
        unit="batch",
        position=1,
        leave=False,
        dynamic_ncols=True,
    ) as progress:
        for images, targets in progress:
            batch_size = images.shape[0]

            images = images.to(device, non_blocking=True)
            targets = {
                name: value.to(device, non_blocking=True)
                for name, value in targets.items()
                if name in ("np", "tp", "hv")
            }

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.set_grad_enabled(training):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp,
                ):
                    predictions = model(images)

                # Official losses are evaluated in float32.
                loss, loss_terms = compute_hovernet_loss(
                    predictions, targets
                )

                if not torch.isfinite(loss).item():
                    raise RuntimeError(
                        f"Non-finite loss during {phase}, epoch {epoch}."
                    )

                if training:
                    scale_before = scaler.get_scale()

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    if (
                        scaler.is_enabled()
                        and scaler.get_scale() < scale_before
                    ):
                        skipped_updates += 1

            if not training:
                pred_np = predictions["np"].argmax(dim=1)
                pred_tp = predictions["tp"].argmax(dim=1)

                # Rows = ground truth, columns = predictions.
                np_indices = targets["np"].reshape(-1) * 2
                np_indices = np_indices + pred_np.reshape(-1)
                np_confusion += torch.bincount(
                    np_indices, minlength=4
                ).reshape(2, 2)

                tp_indices = targets["tp"].reshape(-1) * 6
                tp_indices = tp_indices + pred_tp.reshape(-1)
                tp_confusion += torch.bincount(
                    tp_indices, minlength=36
                ).reshape(6, 6)

            batch_metrics = {
                name: value.detach().item()
                for name, value in loss_terms.items()
            }
            batch_metrics["total_loss"] = loss.detach().item()

            for name, value in batch_metrics.items():
                totals[name] = totals.get(name, 0.0) + value * batch_size

            sample_count += batch_size

            postfix = {
                "batch_loss": f"{batch_metrics['total_loss']:.4f}",
                "avg_loss": f"{totals['total_loss'] / sample_count:.4f}",
            }
            if training:
                postfix["skipped"] = skipped_updates

            progress.set_postfix(postfix, refresh=False)

    if sample_count == 0:
        raise ValueError("The DataLoader produced no samples.")

    metrics = {
        name: value / sample_count
        for name, value in totals.items()
    }

    metrics["samples"] = sample_count
    metrics["skipped_updates"] = skipped_updates

    if not training:
        metrics.update(
            segmentation_metrics(np_confusion, tp_confusion)
        )

    return metrics