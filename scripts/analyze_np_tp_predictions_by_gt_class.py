"""Compare NP and TP predictions on validation patches containing a GT class."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def class_joint_counts(true_tp, pred_np, pred_tp, class_id, num_classes=6):
    """Count NP/TP prediction pairs only on the selected GT class pixels."""
    if not (true_tp.shape == pred_np.shape == pred_tp.shape):
        raise ValueError("GT and predictions must have matching shapes.")
    
    selected = true_tp == class_id
    pairs = pred_np[selected] * num_classes + pred_tp[selected]

    return np.bincount(pairs, minlength=2 * num_classes).reshape(2, num_classes)

def save_patch_figure(image, true_np, true_tp, pred_np, pred_tp,
                      class_id, patch_id, title, output_path):
    """Show maps with consistent TP colors and highlight the selected GT class."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    colors = ["#eeeeee", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(7) - 0.5, 6)
    mask = true_tp == class_id

    # Outside selected GT pixels, missed by NP, detected by NP.
    diagnostic = np.zeros(true_tp.shape, dtype=np.uint8)
    diagnostic[mask & (pred_np == 0)] = 1
    diagnostic[mask & (pred_np == 1)] = 2
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), layout="constrained")
    axes[0, 0].imshow(image)

    if mask.any() and not mask.all():
        axes[0, 0].contour(mask.astype(float), levels=[0.5], colors=["#ff00ff"], linewidths=0.8)

    axes[0, 0].set_title(f"Image: GT class {class_id} outlined")
    axes[0, 1].imshow(true_np, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("NP ground truth")
    axes[0, 2].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
    axes[0, 2].set_title("NP prediction")
    axes[1, 0].imshow(true_tp, cmap=cmap, norm=norm, interpolation="nearest")
    axes[1, 0].set_title("TP ground truth")
    axes[1, 1].imshow(pred_tp, cmap=cmap, norm=norm, interpolation="nearest")
    axes[1, 1].set_title("TP prediction")
    axes[1, 2].imshow(diagnostic, cmap=ListedColormap(["#eeeeee", "#D55E00", "#0072B2"]),
                      vmin=0, vmax=2, interpolation="nearest")
    detected = int((mask & (pred_np == 1)).sum())
    axes[1, 2].set_title(f"NP on GT class {class_id}: {detected}/{int(mask.sum())} detected")
    axes[1, 0].legend(handles=[Patch(color=color, label="0: Background" if i == 0 else f"Class {i}")
                             for i, color in enumerate(colors)], loc="upper center",
                      bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8)
    axes[1, 2].legend(handles=[Patch(color="#D55E00", label="NP background"),
                              Patch(color="#0072B2", label="NP foreground")],
                      loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8)

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(f"{title}\nPatch {patch_id} | Central output region | Before instance post-processing", fontsize=11)
    fig.savefig(output_path, dpi=200, facecolor="white")

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=4, choices=range(1, 6))
    parser.add_argument("--max-figures", type=int, default=6)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.max_figures < 0 or args.num_workers < 0:
        parser.error("--max-figures and --num-workers must be nonnegative.")

    import matplotlib

    matplotlib.use("Agg")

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

    # Load only a trusted checkpoint produced by our training script.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    fold = config["val_fold"]

    if fold != 2:
        raise ValueError("This diagnostic uses validation fold 2; the test fold remains held out.")

    if not torch.cuda.is_available():
        raise RuntimeError("Run this script in the training environment with CUDA available.")

    seed_everything(config["seed"])
    root = Path(args.dataset_root or config.get("dataset_root", Path.home() / "datasets/PanNuke")).expanduser()
    dataset = PanNukeNuclearDataset(
        image_path=root / f"fold_{fold}/images/fold{fold}/images.npy",
        mask_path=root / f"fold_{fold}/masks/fold{fold}/masks.npy",
    )

    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=False,
                        worker_init_fn=seed_worker, generator=make_generator(config["seed"] + 1))

    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    prefix = f"{checkpoint_path.stem}_fold{fold}_class{args.class_id}_np_tp"
    figure_dir = PROJECT_ROOT / "outputs/figures"
    summary_path = PROJECT_ROOT / "outputs/metrics" / f"{prefix}_summary.json"
    existing = list(figure_dir.glob(f"{prefix}_patch*.png"))

    if (summary_path.exists() or existing) and not args.overwrite:
        raise FileExistsError("Diagnostic outputs already exist. Use --overwrite to replace matching files.")

    figure_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    joint = np.zeros((2, 6), dtype=np.int64)
    patch_results = []
    figure_paths = []
    offset = 0

    with torch.inference_mode():
        for images, targets in tqdm(loader, desc="Compare validation NP/TP", unit="batch"):
            # Keep the original validation batching for consistency with earlier analysis.
            with torch.autocast("cuda", dtype=torch.float16, enabled=config.get("amp", False)):
                predictions = model(images.cuda(non_blocking=True))

            if not all(torch.isfinite(predictions[key]).all().item() for key in ("np", "tp")):
                raise RuntimeError("Non-finite NP or TP predictions.")
            
            pred_np = predictions["np"].argmax(1).cpu().numpy()
            pred_tp = predictions["tp"].argmax(1).cpu().numpy()

            for j in range(len(images)):
                true_tp = targets["tp"][j].numpy()

                if not np.any(true_tp == args.class_id):
                    continue

                counts = class_joint_counts(true_tp, pred_np[j], pred_tp[j], args.class_id)
                joint += counts
                patch_id = offset + j
                patch_results.append({"patch_id": patch_id, "gt_pixels": int(counts.sum()),
                                      "np_foreground_pixels": int(counts[1].sum()),
                                      "tp_correct_pixels": int(counts[:, args.class_id].sum())})

                if len(figure_paths) < args.max_figures:
                    h, w = true_tp.shape
                    rgb = images[j].permute(1, 2, 0).numpy()
                    y, x = (rgb.shape[0] - h) // 2, (rgb.shape[1] - w) // 2
                    rgb = rgb[y:y+h, x:x+w].clip(0, 255).astype(np.uint8)
                    path = figure_dir / f"{prefix}_patch{patch_id:04d}.png"

                    save_patch_figure(rgb, targets["np"][j].numpy(), true_tp,
                                      pred_np[j], pred_tp[j], args.class_id, patch_id,
                                      f"{checkpoint_path.stem} | Fold {fold} | Epoch {checkpoint['epoch']}", path)

                    figure_paths.append(str(path))

            offset += len(images)

    total = int(joint.sum())

    def percent(count):
        return 100 * int(count) / total if total else None

    summary = {
        "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
        "fold": fold, "class_id": args.class_id, "evaluated_patches": offset,
        "patches_containing_class": len(patch_results), "gt_class_pixels": total,
        "np_foreground_percent_on_gt_class": percent(joint[1].sum()),
        "np_background_percent_on_gt_class": percent(joint[0].sum()),
        "tp_correct_percent_on_gt_class": percent(joint[:, args.class_id].sum()),
        "tp_background_percent_on_gt_class": percent(joint[:, 0].sum()),
        "np_foreground_but_tp_background_percent": percent(joint[1, 0]),
        "joint_counts_rows_np_columns_tp": joint.tolist(),
        "figure_selection": "First matching patches in dataset index order; not representative sampling.",
        "figures": figure_paths, "per_patch": patch_results,
    }

    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    print(f"GT class {args.class_id}: {total:,} pixels across {len(patch_results)} patches")

    for key in ("np_foreground_percent_on_gt_class", "np_background_percent_on_gt_class",
                "tp_correct_percent_on_gt_class", "tp_background_percent_on_gt_class",
                "np_foreground_but_tp_background_percent"):
        
        value = summary[key]

        print(f"{key}: {value:.2f}%" if value is not None else f"{key}: N/A")

    print(f"Saved {len(figure_paths)} figures to: {figure_dir}")
    print(f"Saved summary: {summary_path}")

if __name__ == "__main__":
    main()
