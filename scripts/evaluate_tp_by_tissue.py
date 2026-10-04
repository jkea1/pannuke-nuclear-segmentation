"""Evaluate all original train/val pixels by tissue and visualize selected patches.

Load only your own trusted checkpoint (includes non-tensor training metadata).
No training, augmentation, oversampling, or test-fold evaluation.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def confusion(true, pred, classes=6):
    true, pred = np.asarray(true), np.asarray(pred)
    if true.shape != pred.shape or true.size == 0:
        raise ValueError("GT and prediction shapes must match and be nonempty.")
    for a in (true, pred):
        if not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() >= classes:
            raise ValueError("Expected integer class IDs within range.")
    return np.bincount((true.astype(np.int64) * classes + pred).ravel(),
                       minlength=classes ** 2).reshape(classes, classes)


def class_metrics(cm, class_id):
    actual, predicted = int(cm[class_id].sum()), int(cm[:, class_id].sum())
    tp = int(cm[class_id, class_id])
    return {"gt_pixels": actual, "predicted_pixels": predicted,
            "true_positive_pixels": tp, "false_positive_pixels": predicted - tp,
            "false_negative_pixels": actual - tp,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / actual if actual else 0.0,
            "f1": 2 * tp / (actual + predicted) if actual + predicted else 0.0,
            "gt_present": bool(actual)}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_tissues(path, size):
    values = np.load(path, allow_pickle=False)
    if values.shape not in ((size,), (size, 1)):
        raise ValueError(f"Unexpected tissue labels shape: {values.shape}")
    names = []
    for value in values.reshape(-1):
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode("utf-8")
        if not isinstance(value, (str, np.str_)) or not value.strip():
            raise ValueError("Expected one tissue name per patch.")
        names.append(value.strip())
    return names


def save_figure(path, rgb, gt, pred, class_id, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    colors = ["#eeeeee", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    h, w = gt.shape
    y, x = (rgb.shape[0] - h) // 2, (rgb.shape[1] - w) // 2
    image = np.clip(rgb[y:y+h, x:x+w] / 255, 0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5), layout="constrained")
    axes[0].imshow(image)
    for ax, labels in ((axes[1], gt), (axes[2], pred)):
        ax.imshow(labels, cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(7) - 0.5, 6), interpolation="nearest")
    hit = (gt == class_id) & (pred == class_id)
    missed = (gt == class_id) & (pred != class_id)
    extra = (gt != class_id) & (pred == class_id)
    overlay = np.zeros((*gt.shape, 4), dtype=np.float32)
    overlay[hit] = [0, 0.8, 0.35, 0.65]
    overlay[missed] = [1, 0.25, 0, 0.65]
    overlay[extra] = [0, 0.6, 1, 0.65]
    axes[3].imshow(image)
    axes[3].imshow(overlay, interpolation="nearest")
    axes[1].legend(handles=[Patch(color=c, label="Background" if i == 0 else f"Class {i}")
                           for i, c in enumerate(colors)], loc="upper center",
                   bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7)
    axes[3].legend(handles=[Patch(color=c, label=label) for c, label in
                           (("#00cc59", "True positive"), ("#ff4000", "False negative"),
                            ("#0099ff", "False positive"))], loc="upper center",
                   bbox_to_anchor=(0.5, -0.02), ncol=1, fontsize=8)
    for ax, label in zip(axes, ("Image (central crop)", "TP ground truth", "TP prediction",
                                f"Class {class_id} pixel errors")):
        ax.set_title(label)
        ax.set_axis_off()
    fig.suptitle(title + f"\nClass {class_id}: TP={hit.sum():,}, FN={missed.sum():,}, FP={extra.sum():,}",
                 fontsize=9)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--class-id", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--preview-tissue", default="Lung")
    parser.add_argument("--train-indices", nargs="+", type=int)
    parser.add_argument("--val-indices", nargs="+", type=int)
    parser.add_argument("--examples-per-split", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--train-types", type=Path)
    parser.add_argument("--val-types", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 0 or args.examples_per_split < 1:
        parser.error("num-workers must be nonnegative; examples-per-split must be positive.")

    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything, seed_worker, make_generator

    checkpoint_path = args.checkpoint.expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    folds = [config["train_fold"], config["val_fold"]]
    if len(set(folds)) != 2 or config.get("test_fold", 3) in folds:
        raise ValueError("Train and val must differ and exclude the test fold.")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the project's CUDA environment for consistent evaluation.")
    root = (args.dataset_root or Path(config.get("dataset_root", Path.home() / "datasets/PanNuke"))).expanduser()
    seed_everything(config["seed"])
    stem = f"{checkpoint_path.stem}_class{args.class_id}_tissue_analysis"
    metrics_dir = PROJECT_ROOT / "outputs/metrics" / stem
    figures_dir = PROJECT_ROOT / "outputs/figures" / stem
    for directory in (metrics_dir, figures_dir):
        if directory.exists() and any(directory.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Outputs exist: {directory}. Use --overwrite to replace matching outputs.")

    datasets, tissues_by_split, selections = {}, {}, {}
    for split, fold in zip(("train", "val"), folds):
        image_dir = root / f"fold_{fold}/images/fold{fold}"
        datasets[split] = PanNukeNuclearDataset(image_dir / "images.npy",
                                              root / f"fold_{fold}/masks/fold{fold}/masks.npy")
        type_path = getattr(args, f"{split}_types") or image_dir / "types.npy"
        tissues = load_tissues(type_path.expanduser(), len(datasets[split]))
        tissues_by_split[split] = tissues
        requested = getattr(args, f"{split}_indices")
        selections[split] = set(requested) if requested is not None else None
        for idx in requested or []:
            if not 0 <= idx < len(tissues) or tissues[idx] != args.preview_tissue:
                raise ValueError(f"{split} patch {idx} is invalid or is not {args.preview_tissue}.")

    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    for directory in (metrics_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)
    metrics_rows, confusion_rows, patch_rows, manifest, summaries = [], [], [], [], {}
    for split, fold in zip(("train", "val"), folds):
        dataset, tissues = datasets[split], tissues_by_split[split]
        matrices = {t: np.zeros((6, 6), dtype=np.int64) for t in sorted(set(tissues))}
        counts = {t: [0, 0] for t in matrices}
        loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False, drop_last=False,
                            num_workers=args.num_workers, pin_memory=True, worker_init_fn=seed_worker,
                            generator=make_generator(config["seed"] + 1))
        offset, rendered = 0, 0
        with torch.inference_mode():
            for images, targets in tqdm(loader, desc=f"Evaluate {split} fold {fold}", unit="batch"):
                with torch.autocast("cuda", dtype=torch.float16, enabled=config.get("amp", False)):
                    logits = model(images.cuda(non_blocking=True))["tp"]
                if not torch.isfinite(logits).all().item():
                    raise RuntimeError("Non-finite TP logits.")
                prediction = logits.argmax(1).cpu().numpy()
                truth = targets["tp"].numpy()
                for j in range(len(images)):
                    idx = offset + j
                    tissue = tissues[idx]
                    cm = confusion(truth[j], prediction[j])
                    matrices[tissue] += cm
                    metrics = class_metrics(cm, args.class_id)
                    counts[tissue][0] += 1
                    counts[tissue][1] += int(metrics["gt_present"])
                    patch_rows.append({"split": split, "fold": fold, "tissue": tissue,
                                       "patch_index": idx, **metrics})
                    selected = (idx in selections[split] if selections[split] is not None else
                                tissue == args.preview_tissue and metrics["gt_present"] and rendered < args.examples_per_split)
                    if selected:
                        filename = f"{checkpoint_path.stem}_fold{fold}_class{args.class_id}_patch{idx:04d}_tp_errors.png"
                        save_figure(figures_dir / filename, images[j].permute(1, 2, 0).numpy(),
                                    truth[j], prediction[j], args.class_id,
                                    f"{checkpoint_path.stem}\n{split} fold {fold} | {tissue} | Patch {idx} | Epoch {checkpoint['epoch']}")
                        manifest.append({"split": split, "fold": fold, "tissue": tissue,
                                         "patch_index": idx, "figure": filename})
                        rendered += 1
                offset += len(images)
        total = sum(matrices.values(), np.zeros((6, 6), dtype=np.int64))
        print(f"\n{split} fold {fold} | Class {args.class_id} | Epoch {checkpoint['epoch']}")
        print("Tissue | GT pixels | Pred pixels | Precision | Recall | F1")
        for tissue, cm in [("ALL", total), *matrices.items()]:
            metrics = class_metrics(cm, args.class_id)
            patches, positive = (len(dataset), sum(v[1] for v in counts.values())) if tissue == "ALL" else counts[tissue]
            metrics_rows.append({"split": split, "fold": fold, "tissue": tissue, "class_id": args.class_id,
                                 "all_patches": patches, "class_patches": positive, **metrics})
            print(f"{tissue} | {metrics['gt_pixels']:,} | {metrics['predicted_pixels']:,} | "
                  f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f}")
            for true_class in range(6):
                confusion_rows.append({"split": split, "fold": fold, "tissue": tissue,
                                       "true_class": true_class,
                                       **{f"predicted_{i}": int(cm[true_class, i]) for i in range(6)}})
        summaries[split] = {"fold": fold, "samples": offset,
                            "class_metrics": class_metrics(total, args.class_id),
                            "tp_macro_f1": float(np.mean([class_metrics(total, i)["f1"] for i in range(1, 6)]))}
    write_csv(metrics_dir / "per_tissue_metrics.csv", metrics_rows)
    write_csv(metrics_dir / "per_tissue_confusion.csv", confusion_rows)
    write_csv(metrics_dir / "per_patch_metrics.csv", patch_rows)
    if manifest:
        write_csv(metrics_dir / "preview_manifest.csv", manifest)
    metadata = {"checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
                "class_id": args.class_id, "splits": summaries,
                "preview_tissue": args.preview_tissue,
                "preview_selection": "Explicit indices, or first positive patches if omitted",
                "note": "Pixel metrics over ALL original patches, including GT-negative patches. "
                        "No augmentation/oversampling. Zero-division=0; check gt_present. "
                        "Tissue labels are patch-level. No instance postprocessing."}
    (metrics_dir / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nTables: {metrics_dir}\nFigures: {figures_dir}")


if __name__ == "__main__":
    main()
