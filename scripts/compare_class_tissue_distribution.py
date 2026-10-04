"""Compare a GT nucleus class across folds, grouped by patch tissue labels.

Uses the project's target builder, original patches, and no model predictions.
Tissue labels describe patches, not independently annotated nucleus tissues.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def tissue_name(value):
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    if not isinstance(value, (str, np.str_)) or not value.strip():
        raise ValueError("types.npy must contain nonempty tissue names, one per patch.")
    return value.strip()


def summarize(records, tissues):
    """Each record is one original patch; zero-count tissues remain explicit."""
    total_class = sum(r["class_pixels"] for r in records)
    total_positive = sum(r["class_pixels"] > 0 for r in records)
    rows = []
    for tissue in tissues:
        group = [r for r in records if r["tissue"] == tissue]
        pixels = sum(r["class_pixels"] for r in group)
        target_pixels = sum(r["target_pixels"] for r in group)
        positive = sum(r["class_pixels"] > 0 for r in group)
        rows.append({
            "tissue": tissue,
            "all_patches": len(group),
            "class_patches": positive,
            "class_pixels": pixels,
            "class_patch_percent_within_tissue": 100 * positive / len(group) if group else None,
            "class_pixel_percent_within_tissue": 100 * pixels / target_pixels if target_pixels else None,
            "share_of_fold_class_pixels_percent": 100 * pixels / total_class if total_class else None,
            "share_of_fold_class_patches_percent": 100 * positive / total_positive if total_positive else None,
        })
    return rows


def choose_examples(records, tissue, count, seed):
    candidates = [r["patch_index"] for r in records
                  if r["tissue"] == tissue and r["class_pixels"] > 0]
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(candidates, min(count, len(candidates)), replace=False))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_fold(root, fold, types_override):
    image_dir = root / f"fold_{fold}/images/fold{fold}"
    type_path = types_override.expanduser().resolve() if types_override else image_dir / "types.npy"
    if not type_path.is_file():
        raise FileNotFoundError(f"Tissue labels not found: {type_path}. Supply --train-types or --val-types.")
    images = np.load(image_dir / "images.npy", mmap_mode="r", allow_pickle=False)
    masks = np.load(root / f"fold_{fold}/masks/fold{fold}/masks.npy", mmap_mode="r", allow_pickle=False)
    types = np.load(type_path, allow_pickle=False)
    if types.shape not in ((len(images),), (len(images), 1)):
        raise ValueError(f"Fold {fold}: unexpected types shape {types.shape}.")
    tissues = [tissue_name(v) for v in types.reshape(-1)]
    if (len(images) != len(masks) or images.ndim != 4 or images.shape[-1] != 3
            or images.shape[1:3] != masks.shape[1:3]):
        raise ValueError(f"Fold {fold}: image/mask sizes do not match.")
    return images, masks, tissues, str(type_path)


def render_examples(path, tissue, selections, arrays, target_builder, class_id, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    count = max(1, *(len(v) for v in selections.values()))
    fig, axes = plt.subplots(count, 4, figsize=(12, 3.2 * count), squeeze=False,
                             layout="constrained")
    for side, split in enumerate(("train", "val")):
        images, masks, _, _ = arrays[split]
        for row in range(count):
            left, right = axes[row, 2 * side:2 * side + 2]
            if row >= len(selections[split]):
                left.text(0.5, 0.5, "No further class-containing patches", ha="center", va="center",
                          wrap=True, transform=left.transAxes)
                left.set_axis_off()
                right.set_axis_off()
                continue
            idx = selections[split][row]
            tp = np.asarray(target_builder(masks[idx])[2])
            h, w = tp.shape
            image = np.asarray(images[idx], dtype=np.float32)
            y, x = (image.shape[0] - h) // 2, (image.shape[1] - w) // 2
            image = np.clip(image[y:y+h, x:x+w] / 255, 0, 1)
            positive = tp == class_id
            overlay = np.zeros((h, w, 4), dtype=np.float32)
            overlay[positive] = [1, 0.8, 0, 0.55]
            left.imshow(image)
            right.imshow(image)
            right.imshow(overlay, interpolation="nearest")
            left.set_title(f"{split} | patch {idx:04d} | original")
            right.set_title(f"GT class {class_id}: {positive.sum():,} pixels")
            left.set_axis_off()
            right.set_axis_off()
    fig.suptitle(f"{prefix}\n{tissue} | Central target region | Yellow = GT class {class_id}\n"
                 "Seeded random examples within tissue; rows are not matched nuclei", fontsize=10)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path.home() / "datasets/PanNuke")
    parser.add_argument("--train-fold", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--val-fold", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--train-types", type=Path)
    parser.add_argument("--val-types", type=Path)
    parser.add_argument("--class-id", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--examples-per-tissue", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.train_fold == args.val_fold or args.examples_per_tissue < 1 or args.seed < 0:
        parser.error("Use different folds, a positive example count, and a nonnegative seed.")

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from pannuke_nuclear.targets import build_hovernet_targets
    from tqdm import tqdm

    root = args.dataset_root.expanduser().resolve()
    prefix = f"pannuke_fold{args.train_fold}_vs_fold{args.val_fold}_class{args.class_id}"
    metric_dir = args.output_root.expanduser().resolve() / "metrics" / prefix
    figure_dir = args.output_root.expanduser().resolve() / "figures" / prefix
    for directory in (metric_dir, figure_dir):
        if directory.exists() and any(directory.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Outputs exist: {directory}. Use --overwrite or another --output-root.")
    arrays, records, fold_summary = {}, {}, {}
    for split, fold, override in (("train", args.train_fold, args.train_types),
                                  ("val", args.val_fold, args.val_types)):
        arrays[split] = load_fold(root, fold, override)
        images, masks, tissues, type_path = arrays[split]
        records[split] = []
        shapes = set()
        for idx in tqdm(range(len(images)), desc=f"Inspect {split} fold {fold}", unit="patch"):
            tp = np.asarray(build_hovernet_targets(masks[idx])[2])
            if tp.ndim != 2 or tp.size == 0 or tp.min() < 0 or tp.max() > 5:
                raise ValueError("Expected a nonempty 2D TP map with IDs 0..5.")
            shapes.add(tp.shape)
            records[split].append({"split": split, "fold": fold, "patch_index": idx,
                                   "tissue": tissues[idx], "class_id": args.class_id,
                                   "class_pixels": int((tp == args.class_id).sum()),
                                   "target_pixels": int(tp.size)})
        pixels = sum(r["class_pixels"] for r in records[split])
        patches = sum(r["class_pixels"] > 0 for r in records[split])
        fold_summary[split] = {"fold": fold, "all_patches": len(images), "class_pixels": pixels,
                               "class_patches": patches, "target_shapes": sorted(shapes),
                               "types_path": type_path}
        print(f"{split} fold {fold}: class {args.class_id} = {pixels:,} pixels in {patches:,}/{len(images):,} patches")

    tissues = sorted(set(arrays["train"][2]) | set(arrays["val"][2]))
    tables = {s: summarize(records[s], tissues) for s in records}
    summary_rows = [{"split": s, "fold": fold_summary[s]["fold"], "class_id": args.class_id, **row}
                    for s in tables for row in tables[s]]
    print("\nTissue | Train class patches / all | Val class patches / all | Train / val class pixels")
    for a, b in zip(tables["train"], tables["val"]):
        print(f"{a['tissue']} | {a['class_patches']}/{a['all_patches']} | "
              f"{b['class_patches']}/{b['all_patches']} | {a['class_pixels']:,} / {b['class_pixels']:,}")

    for directory in (metric_dir, figure_dir):
        directory.mkdir(parents=True, exist_ok=True)
    write_csv(metric_dir / "tissue_distribution.csv", summary_rows)
    all_records = records["train"] + records["val"]
    write_csv(metric_dir / "patch_inventory.csv", all_records)
    preview_rows = []
    for tissue_index, tissue in enumerate(tissues):
        selections = {s: choose_examples(records[s], tissue, args.examples_per_tissue,
                                         args.seed + 1000 * tissue_index + fold_summary[s]["fold"])
                      for s in records}
        if not any(selections.values()):
            continue
        # Numeric tissue index avoids filename collisions and unsafe path characters.
        filename = f"{prefix}_tissue{tissue_index:02d}_seed{args.seed}.png"
        for split, indices in selections.items():
            for rank, idx in enumerate(indices, 1):
                preview_rows.append({"tissue": tissue, "split": split, "patch_index": idx,
                                     "row": rank, "figure": filename})
        render_examples(figure_dir / filename, tissue, selections, arrays,
                        build_hovernet_targets, args.class_id, prefix)
    if preview_rows:
        write_csv(metric_dir / "preview_manifest.csv", preview_rows)
    metadata = {"class_id": args.class_id, "seed": args.seed,
                "examples_per_tissue": args.examples_per_tissue,
                "dataset_root": str(root), "folds": fold_summary,
                "note": "Original GT targets; no augmentation, sampling or predictions. Tissue labels are per patch."}
    (metric_dir / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nTables: {metric_dir}\nFigures: {figure_dir}")


if __name__ == "__main__":
    main()
