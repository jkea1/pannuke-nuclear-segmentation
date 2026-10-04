"""Validation metrics from every original pixel, accumulated over the full fold."""
import numpy as np


def type_scores(matrix):
    matrix = np.asarray(matrix)
    true = matrix.sum(1)
    predicted = matrix.sum(0)
    correct = matrix.diagonal()
    precision = np.divide(correct, predicted, out=np.zeros(6, dtype=float), where=predicted > 0)
    recall = np.divide(correct, true, out=np.zeros(6, dtype=float), where=true > 0)
    f1 = np.divide(2 * correct, true + predicted, out=np.zeros(6, dtype=float), where=true + predicted > 0)
    return precision, recall, f1


def run_validation(model, loader, device, amp=False, epoch=0):
    import torch
    from tqdm import tqdm
    from .losses import compute_hovernet_loss

    model.eval()
    cm = torch.zeros((6, 6), dtype=torch.int64, device=device)
    np_cm = torch.zeros((2, 2), dtype=torch.int64, device=device)
    sums, samples = {}, 0
    with torch.inference_mode(), tqdm(loader, desc=f"Val epoch {epoch}", unit="batch",
                                     position=1, leave=False, dynamic_ncols=True) as progress:
        for images, targets in progress:
            images = images.to(device, non_blocking=True)
            targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()
                       if k in ("np", "tp", "hv")}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                predictions = model(images)
            total, terms = compute_hovernet_loss(predictions, targets)
            if not torch.isfinite(total).item():
                raise RuntimeError("Non-finite validation loss.")
            size = len(images)
            samples += size
            for key, value in {**terms, "total_loss": total}.items():
                sums[key] = sums.get(key, 0.0) + value.item() * size
            cm += torch.bincount((targets["tp"].long() * 6 + predictions["tp"].argmax(1)).flatten(),
                                 minlength=36).reshape(6, 6)
            np_cm += torch.bincount((targets["np"].long() * 2 + predictions["np"].argmax(1)).flatten(),
                                    minlength=4).reshape(2, 2)
            progress.set_postfix(avg_loss=f"{sums['total_loss'] / samples:.4f}")
    if not samples:
        raise ValueError("Empty validation loader.")
    matrix = cm.cpu().numpy()
    ncm = np_cm.cpu().numpy()
    denominator = int(ncm[1].sum() + ncm[:, 1].sum())
    precision, recall, f1 = type_scores(matrix)
    metrics = {k: v / samples for k, v in sums.items()}
    metrics.update(np_dice_score=2 * int(ncm[1, 1]) / denominator if denominator else 1.0,
                   tp_pixel_accuracy=float(matrix.trace() / matrix.sum()),
                   tp_macro_f1=float(f1[1:].mean()))
    for c in range(6):
        metrics[f"tp_class{c}_precision"] = float(precision[c])
        metrics[f"tp_class{c}_recall"] = float(recall[c])
        metrics[f"tp_class{c}_f1"] = float(f1[c])
    return metrics, matrix
