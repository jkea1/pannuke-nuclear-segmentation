import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save figures without opening separate windows.

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pannuke_nuclear.data import PanNukeNuclearDataset
from pannuke_nuclear.models import build_hovernet
from pannuke_nuclear.losses import compute_hovernet_loss
from pannuke_nuclear.reproducibility import (
    seed_everything,
    seed_worker,
    make_generator,
)


def configure_warnings():
    # Suppress only the previously reviewed compatibility warnings.
    warnings.filterwarnings(
        "ignore",
        message=r"torch\.meshgrid: in an upcoming release.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Only one label was provided to `remove_small_objects`.*",
        category=UserWarning,
    )


def initialize_worker(worker_id):
    seed_worker(worker_id)
    configure_warnings()


def save_csv(path, fieldnames, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_prediction_figure(image, targets, predictions, path, title):
    # Show the same central area as the model output.
    height, width = predictions["np"].shape

    rgb = image.permute(1, 2, 0).cpu().numpy()
    rgb = rgb.clip(0, 255).astype(np.uint8)

    start_y = (rgb.shape[0] - height) // 2
    start_x = (rgb.shape[1] - width) // 2
    rgb = rgb[
        start_y:start_y + height,
        start_x:start_x + width,
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15, 4))

    axes[0].imshow(rgb)
    axes[0].set_title("Image: central crop")

    panels = [
        ("NP ground truth", targets["np"], "gray", 1),
        ("NP prediction", predictions["np"], "gray", 1),
        ("TP ground truth", targets["tp"], "tab10", 5),
        ("TP prediction", predictions["tp"], "tab10", 5),
    ]

    for ax, (label, array, cmap, vmax) in zip(axes[1:], panels):
        ax.imshow(
            array.cpu().numpy(),
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            interpolation="nearest",
        )
        ax.set_title(label)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path

    # Load only your own trusted checkpoint.
    # weights_only=False is needed for its saved NumPy/Python RNG metadata.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    config = checkpoint["config"]

    seed_everything(config["seed"])
    configure_warnings()

    if not torch.cuda.is_available():
        raise RuntimeError("Official MSGE loss requires CUDA.")

    device = torch.device("cuda")
    fold = config["val_fold"]

    if fold != 2:
        raise ValueError("This analysis is intended for validation fold 2.")

    dataset_root = Path(config["dataset_root"]).expanduser()

    dataset = PanNukeNuclearDataset(
        image_path=(
            dataset_root / f"fold_{fold}" / "images"
            / f"fold{fold}" / "images.npy"
        ),
        mask_path=(
            dataset_root / f"fold_{fold}" / "masks"
            / f"fold{fold}" / "masks.npy"
        ),
    )

    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=initialize_worker,
        generator=make_generator(config["seed"] + 1),
    )

    # Restore the entire trained model, including all three decoders.
    model = build_hovernet()
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(device)
    model.eval()

    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{checkpoint_path.stem}_fold{fold}"

    class_path = metrics_dir / f"{prefix}_tp_per_class_metrics.csv"
    confusion_path = metrics_dir / f"{prefix}_tp_confusion_matrix.csv"
    summary_path = metrics_dir / f"{prefix}_validation_analysis.json"

    sample_indices = [
        idx for idx in (0, 81, 100)
        if idx < len(dataset)
    ]
    figure_paths = {
        idx: figures_dir / f"{prefix}_patch{idx:04d}_prediction_maps.png"
        for idx in sample_indices
    }

    output_paths = [
        class_path,
        confusion_path,
        summary_path,
        *figure_paths.values(),
    ]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")

    # Rows represent ground truth; columns represent predictions.
    tp_confusion = torch.zeros(
        (6, 6), dtype=torch.int64, device=device
    )
    np_confusion = torch.zeros(
        (2, 2), dtype=torch.int64, device=device
    )

    loss_totals = {}
    sample_count = 0

    with torch.inference_mode():
        for images, targets in tqdm(
            loader,
            desc="Analyze validation",
            unit="batch",
        ):
            images = images.to(device, non_blocking=True)
            targets = {
                name: value.to(device, non_blocking=True)
                for name, value in targets.items()
                if name in ("np", "tp", "hv")
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=config["amp"],
            ):
                predictions = model(images)

            total_loss, loss_terms = compute_hovernet_loss(
                predictions, targets
            )

            if not torch.isfinite(total_loss).item():
                raise RuntimeError("Non-finite validation loss.")

            batch_size = images.shape[0]

            for name, value in {
                **loss_terms,
                "total_loss": total_loss,
            }.items():
                loss_totals[name] = (
                    loss_totals.get(name, 0.0)
                    + value.item() * batch_size
                )

            # Select the highest-scoring class at each pixel.
            pred_np = predictions["np"].argmax(dim=1)
            pred_tp = predictions["tp"].argmax(dim=1)

            np_pairs = targets["np"] * 2 + pred_np
            np_confusion += torch.bincount(
                np_pairs.reshape(-1),
                minlength=4,
            ).reshape(2, 2)

            tp_pairs = targets["tp"] * 6 + pred_tp
            tp_confusion += torch.bincount(
                tp_pairs.reshape(-1),
                minlength=36,
            ).reshape(6, 6)

            # shuffle=False lets us identify the original patch indices.
            for idx in sample_indices:
                if sample_count <= idx < sample_count + batch_size:
                    local_idx = idx - sample_count

                    save_prediction_figure(
                        image=images[local_idx],
                        targets={
                            "np": targets["np"][local_idx],
                            "tp": targets["tp"][local_idx],
                        },
                        predictions={
                            "np": pred_np[local_idx],
                            "tp": pred_tp[local_idx],
                        },
                        path=figure_paths[idx],
                        title=(
                            f"Fold {fold} | Patch {idx} | "
                            f"Epoch {checkpoint['epoch']} | "
                            "Before instance postprocessing"
                        ),
                    )

            sample_count += batch_size

    if sample_count == 0:
        raise ValueError("Validation dataset is empty.")

    cm = tp_confusion.cpu().numpy()

    true_pixels = cm.sum(axis=1)
    predicted_pixels = cm.sum(axis=0)
    true_positive = cm.diagonal()

    precision = np.divide(
        true_positive,
        predicted_pixels,
        out=np.zeros(6, dtype=float),
        where=predicted_pixels > 0,
    )
    recall = np.divide(
        true_positive,
        true_pixels,
        out=np.zeros(6, dtype=float),
        where=true_pixels > 0,
    )
    f1_denominator = true_pixels + predicted_pixels
    f1 = np.divide(
        2 * true_positive,
        f1_denominator,
        out=np.zeros(6, dtype=float),
        where=f1_denominator > 0,
    )

    class_rows = []
    for class_id in range(6):
        class_rows.append({
            "class_id": class_id,
            "true_pixels": int(true_pixels[class_id]),
            "predicted_pixels": int(predicted_pixels[class_id]),
            "true_positive_pixels": int(true_positive[class_id]),
            "precision": float(precision[class_id]),
            "recall": float(recall[class_id]),
            "f1": float(f1[class_id]),
        })

    save_csv(
        class_path,
        list(class_rows[0]),
        class_rows,
    )

    confusion_rows = [
        {
            "true_class": i,
            **{
                f"predicted_{j}": int(cm[i, j])
                for j in range(6)
            },
        }
        for i in range(6)
    ]
    save_csv(
        confusion_path,
        list(confusion_rows[0]),
        confusion_rows,
    )

    np_cm = np_confusion.cpu().numpy()
    np_denominator = int(
        np_cm[1, :].sum() + np_cm[:, 1].sum()
    )
    np_dice_score = (
        2 * int(np_cm[1, 1]) / np_denominator
        if np_denominator > 0
        else 1.0
    )

    summary = {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint["epoch"],
        "validation_fold": fold,
        "samples": sample_count,
        "region": "central_164x164",
        "losses": {
            name: value / sample_count
            for name, value in loss_totals.items()
        },
        "np_dice_score": np_dice_score,
        "tp_pixel_accuracy": float(
            true_positive.sum() / cm.sum()
        ),
        # Exclude background; undefined class F1 is recorded as zero.
        "tp_macro_f1": float(f1[1:].mean()),
        "tp_macro_f1_class_ids": [1, 2, 3, 4, 5],
        "zero_division": 0,
    }

    with summary_path.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(f"\nCheckpoint epoch: {checkpoint['epoch']}")
    print(f"Validation loss: {summary['losses']['total_loss']:.6f}")
    print(f"NP Dice: {np_dice_score:.6f}")
    print(f"TP macro F1: {summary['tp_macro_f1']:.6f}")

    print("\nClass | GT pixels | Pred pixels | Precision | Recall | F1")
    for row in class_rows:
        print(
            f"{row['class_id']:5d} | "
            f"{row['true_pixels']:9d} | "
            f"{row['predicted_pixels']:11d} | "
            f"{row['precision']:.4f} | "
            f"{row['recall']:.4f} | "
            f"{row['f1']:.4f}"
        )

    print("\nSaved outputs:")
    for path in output_paths:
        print(path)


if __name__ == "__main__":
    main()