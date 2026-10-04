"""Compare original, geometry-only, H&E-only and combined augmentation."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path.home() / "datasets/PanNuke")
    parser.add_argument("--sample-indices", nargs="+", type=int)
    parser.add_argument("--class-id", type=int, choices=range(1, 6))
    parser.add_argument("--max-patches", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_patches < 1:
        parser.error("--max-patches must be positive.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    from tqdm import tqdm
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from pannuke_nuclear.augmentations import build_augmentation
    from pannuke_nuclear.targets import build_hovernet_targets

    config_path = args.config if args.config.is_absolute() else PROJECT_ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if build_augmentation(config.get("augmentation", "none")) is None:
        raise ValueError("The selected config has no augmentation.")
    fold = config["train_fold"]
    root = args.dataset_root.expanduser()
    images = np.load(root / f"fold_{fold}/images/fold{fold}/images.npy", mmap_mode="r")
    masks = np.load(root / f"fold_{fold}/masks/fold{fold}/masks.npy", mmap_mode="r")
    if len(images) != len(masks):
        raise ValueError("Image/mask sample counts differ.")

    if args.sample_indices is not None:
        candidates = args.sample_indices
    elif args.class_id is not None:
        candidates = range(len(images))
    else:
        candidates = range(min(args.max_patches, len(images)))
    selected = []
    for idx in tqdm(candidates, desc="Select preview patches", unit="patch"):
        if not 0 <= idx < len(images):
            raise ValueError(f"Invalid patch index: {idx}")
        if args.class_id is not None:
            # Same non-overwrite rule and central crop as training.
            true_tp = build_hovernet_targets(masks[idx])[2]
            if not np.any(true_tp == args.class_id):
                continue
        if idx not in selected:
            selected.append(idx)
        if len(selected) == args.max_patches:
            break
    if not selected:
        raise ValueError("No matching preview patches.")

    output_dir = PROJECT_ROOT / "outputs/figures"
    paths = [output_dir / f"{config_path.stem}_fold{fold}_patch{i:04d}_augmentation_preview_seed{args.seed}.png" for i in selected]
    for path in paths:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Already exists: {path}. Use --overwrite to replace it.")
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#eeeeee", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(7) - 0.5, 6)
    modes = [("Original", False, False, "none"), ("Geometry only", True, False, "none"),
             ("H&E only", False, True, "none"), ("Full pipeline", True, True, "full")]
    if config["augmentation"].get("appearance", {}).get("enabled", False):
        modes += [("Brightness / contrast", False, False, "bc"),
                  ("Blur only", False, False, "blur"), ("Noise only", False, False, "noise")]
    for idx, path in zip(selected, paths):
        fig, axes = plt.subplots(5, len(modes), figsize=(3.5 * len(modes), 16), layout="constrained")
        for col, (title, geometry, stain, appearance) in enumerate(modes):
            aug_config = deepcopy(config["augmentation"])
            aug_config.setdefault("geometry", {})["enabled"] = geometry
            aug_config.setdefault("stain", {})["enabled"] = stain
            # Make stain effects visible in the preview, retaining configured strength.
            # Training still uses the original configured probability (0.5).
            if appearance != "full":
                aug_config["stain"]["p"] = 1.0
                settings = aug_config.setdefault("appearance", {})
                settings["enabled"] = appearance != "none"
                settings["brightness_contrast_p"] = float(appearance == "bc")
                settings["blur_p"] = float(appearance == "blur")
                settings["noise_p"] = float(appearance == "noise")
            transform = build_augmentation(aug_config)
            image, mask = transform(images[idx], masks[idx], rng=np.random.default_rng(args.seed + idx))
            print(f"Patch {idx} | {title} | Applied parameters: {transform.last_parameters}")
            np_map, hv_map, tp_map, _ = build_hovernet_targets(mask)
            h, w = np_map.shape
            y, x = (image.shape[0]-h)//2, (image.shape[1]-w)//2
            axes[0, col].imshow(np.clip(image[y:y+h, x:x+w] / 255.0, 0, 1))
            axes[0, col].set_title(title)
            axes[1, col].imshow(np_map, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[2, col].imshow(tp_map, cmap=cmap, norm=norm, interpolation="nearest")
            h_plot = axes[3, col].imshow(hv_map[..., 0], cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
            axes[4, col].imshow(hv_map[..., 1], cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
            if not np.isfinite(hv_map).all():
                raise ValueError("Non-finite HV target in preview.")
            print(f"Patch {idx} | {title} | Class 4 target pixels: {int((tp_map == 4).sum())}")
        for row, label in enumerate(("Image (central crop)", "NP target", "TP target", "H target", "V target")):
            axes[row, 0].set_ylabel(label)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.colorbar(h_plot, ax=axes[3:, :].ravel().tolist(), shrink=0.6, label="Normalized offset")
        axes[2, 0].legend(handles=[Patch(color=c, label="Background" if i == 0 else f"Class {i}") for i,c in enumerate(colors)],
                          loc="upper left", fontsize=6)
        fig.suptitle(f"{config_path.stem} | Training fold {fold} | Patch {idx}\n"
                     "Isolated effects forced for preview; full pipeline uses training probabilities. H/V recomputed after geometry.", fontsize=10)
        fig.savefig(path, dpi=160, facecolor="white")
        plt.close(fig)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
