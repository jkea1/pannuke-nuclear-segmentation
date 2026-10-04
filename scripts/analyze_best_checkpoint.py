"""Evaluate a saved HoVer-Net checkpoint on the original train or val split.

Save this file in scripts/. No training or test-fold evaluation is performed.
Only load checkpoints that you created and trust: weights_only=False is used
because these checkpoints also contain NumPy/Python RNG state.
"""
import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from pannuke_nuclear.data import PanNukeNuclearDataset
from pannuke_nuclear.models import build_hovernet
from pannuke_nuclear.losses import compute_hovernet_loss, configure_loss
from pannuke_nuclear.reproducibility import seed_everything, seed_worker, make_generator


def worker_init(worker_id):
    seed_worker(worker_id)
    warnings.filterwarnings("ignore", message=r"Only one label was provided to `remove_small_objects`.*", category=UserWarning)


def save_csv(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    # Trusted, self-generated checkpoint, including non-tensor RNG metadata.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    ce_implementation = config.get("ce_implementation", "official_probability")
    configure_loss(ce_implementation, config.get("tp_class_weights"))
    seed_everything(config["seed"])
    worker_init(0)
    warnings.filterwarnings("ignore", message=r"torch\.meshgrid: in an upcoming release.*", category=UserWarning)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the official MSGE loss.")
    fold = config[f"{args.split}_fold"]
    if fold == config.get("test_fold", 3):
        raise ValueError("The test fold is excluded from this diagnostic.")
    split_label = "training" if args.split == "train" else "validation"
    root = Path(args.dataset_root or config.get("dataset_root", str(Path.home() / "datasets/PanNuke"))).expanduser()
    dataset = PanNukeNuclearDataset(
        image_path=root / f"fold_{fold}/images/fold{fold}/images.npy",
        mask_path=root / f"fold_{fold}/masks/fold{fold}/masks.npy",
    )
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False,
                        worker_init_fn=worker_init, generator=make_generator(config["seed"] + 1))
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    amp = config.get("amp", False)
    stem = f"{checkpoint_path.stem}_fold{fold}"
    metrics_dir = PROJECT_ROOT / "outputs/metrics"
    figures_dir = PROJECT_ROOT / "outputs/figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    sample_ids = [i for i in (0, 81, 100) if i < len(dataset)]
    paths = {
        "classes": metrics_dir / f"{stem}_tp_per_class_metrics.csv",
        "confusion": metrics_dir / f"{stem}_tp_confusion_matrix.csv",
        "summary": metrics_dir / f"{stem}_{split_label}_analysis.json",
    }
    preview_paths = {i: figures_dir / f"{stem}_patch{i:04d}_prediction_maps.png" for i in sample_ids}
    for p in [*paths.values(), *preview_paths.values()]:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite: {p}")
    cm = torch.zeros((6, 6), dtype=torch.int64, device="cuda")
    np_cm = torch.zeros((2, 2), dtype=torch.int64, device="cuda")
    probability_sum = torch.zeros(6, dtype=torch.float64, device="cuda")
    losses = {}
    samples = 0
    offset = 0
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=f"Evaluate {split_label} fold {fold}", unit="batch"):
            images = images.cuda(non_blocking=True)
            targets = {k: v.cuda(non_blocking=True) for k, v in targets.items() if k in ("np", "tp", "hv")}
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                predictions = model(images)
            total, terms = compute_hovernet_loss(predictions, targets)
            if not torch.isfinite(total).item():
                raise RuntimeError("Non-finite evaluation loss.")
            for k, v in {**terms, "total_loss": total}.items():
                losses[k] = losses.get(k, 0.0) + v.item() * len(images)
            pred_tp = predictions["tp"].argmax(1)
            pred_np = predictions["np"].argmax(1)
            cm += torch.bincount((targets["tp"] * 6 + pred_tp).flatten(), minlength=36).reshape(6, 6)
            np_cm += torch.bincount((targets["np"] * 2 + pred_np).flatten(), minlength=4).reshape(2, 2)
            probability_sum += predictions["tp"].float().softmax(1).sum((0, 2, 3), dtype=torch.float64)
            for idx in sample_ids:
                if offset <= idx < offset + len(images):
                    j = idx - offset
                    rgb = images[j].permute(1, 2, 0).cpu().numpy().clip(0, 255).astype(np.uint8)
                    h, w = pred_np.shape[-2:]
                    y, x = (rgb.shape[0] - h) // 2, (rgb.shape[1] - w) // 2
                    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6))
                    axes[0].imshow(rgb[y:y+h, x:x+w])
                    arrays = [targets["np"][j], pred_np[j], targets["tp"][j], pred_tp[j]]
                    for n, (ax, a) in enumerate(zip(axes[1:], arrays)):
                        ax.imshow(a.cpu().numpy(), cmap="gray" if n < 2 else "tab10", vmin=0, vmax=1 if n < 2 else 5, interpolation="nearest")
                    for ax, title in zip(axes, ["Image (central crop)", "NP ground truth", "NP prediction", "TP ground truth", "TP prediction"]):
                        ax.set_title(title, fontsize=10)
                        ax.axis("off")
                    fig.suptitle(f"{split_label.title()} fold {fold} | Patch {idx} | Epoch {checkpoint['epoch']} | Before instance postprocessing", fontsize=10)
                    fig.tight_layout()
                    fig.savefig(preview_paths[idx], dpi=170)
                    plt.close(fig)
            offset += len(images)
            samples += len(images)
    matrix = cm.cpu().numpy()
    actual, predicted = matrix.sum(1), matrix.sum(0)
    tp = matrix.diagonal()
    precision = np.divide(tp, predicted, out=np.zeros(6, dtype=float), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(6, dtype=float), where=actual > 0)
    f1 = np.divide(2 * tp, actual + predicted, out=np.zeros(6, dtype=float), where=(actual + predicted) > 0)
    mean_prob = probability_sum.cpu().numpy() / matrix.sum()
    rows = [[i, "background" if i == 0 else f"type_{i}", int(actual[i]), int(predicted[i]), int(tp[i]), float(precision[i]), float(recall[i]), float(f1[i]), float(mean_prob[i])] for i in range(6)]
    save_csv(paths["classes"], ["class_id", "class_label", "true_pixels", "predicted_pixels", "true_positive_pixels", "precision", "recall", "f1", "mean_probability"], rows)
    save_csv(paths["confusion"], ["true_class"] + [f"predicted_{i}" for i in range(6)], [[i, *matrix[i].tolist()] for i in range(6)])
    ncm = np_cm.cpu().numpy()
    denom = int(ncm[1].sum() + ncm[:, 1].sum())
    summary = {
        "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
        "split": args.split, "fold": fold, "samples": samples, "region": "central_164x164",
        "sampling": "All original patches once; no oversampling or augmentation",
        "model_mode": "eval",
        "amp": amp, "losses": {k: v / samples for k, v in losses.items()},
        "ce_implementation": ce_implementation,
        "tp_class_weights": config.get("tp_class_weights"),
        "np_dice_score": 2 * int(ncm[1, 1]) / denom if denom else 1.0,
        "tp_pixel_accuracy": float(tp.sum() / matrix.sum()),
        "tp_macro_f1": float(f1[1:].mean()), "zero_division": 0,
        "note": "Pixel-level metrics; TP class IDs follow the existing PanNuke channel order. No instance metrics or test-fold evaluation.",
    }
    if args.split == "val":
        summary["validation_fold"] = fold
        summary["stored_val_loss"] = checkpoint["metrics"].get("val_loss")
        summary["stored_tp_macro_f1"] = checkpoint["metrics"].get("val_tp_macro_f1")
    with paths["summary"].open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nEvaluation split: {split_label} | Fold: {fold} | Samples: {samples}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Evaluation loss: {summary['losses']['total_loss']:.6f}")
    print(f"NP Dice: {summary['np_dice_score']:.6f}")
    print(f"TP macro F1: {summary['tp_macro_f1']:.6f}")
    print("\nClass | GT pixels | Pred pixels | Precision | Recall | F1")
    for row in rows:
        print(f"{row[0]:5d} | {row[2]:9d} | {row[3]:11d} | {row[5]:.4f} | {row[6]:.4f} | {row[7]:.4f}")
    print("\nOutputs:")
    for p in [*paths.values(), *preview_paths.values()]:
        print(p)


if __name__ == "__main__":
    main()
