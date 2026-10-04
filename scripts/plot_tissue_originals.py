"""Make a 5-column, 4-row original-image gallery from one selected patch per tissue."""
import argparse
import csv
from pathlib import Path

import numpy as np


def read_selection(path):
    selected = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if "selected" in row and int(row["selected"]) != 1:
                continue
            tissue = row["tissue"]
            if tissue in selected:
                raise ValueError(f"More than one selected patch for {tissue}")
            selected[tissue] = int(row["patch"])
    if not 1 <= len(selected) <= 20:
        raise ValueError("Select one patch per tissue, with 1..20 tissues total")
    return sorted(selected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--selection-csv", type=Path,
                        help="Previous gallery selection.csv, or CSV with tissue,patch columns")
    selection.add_argument("--random", action="store_true", help="Randomly choose one patch per tissue")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--exclude-selection-csv", type=Path, help="Exclude previously selected patches in random mode")
    parser.add_argument("--dataset-root", type=Path, default=Path.home() / "datasets/PanNuke")
    parser.add_argument("--fold", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.exclude_selection_csv is not None and not args.random:
        parser.error("--exclude-selection-csv requires --random")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    selection_output = args.output.with_name(args.output.stem + "_selection.csv")
    if selection_output.exists():
        raise FileExistsError(f"Refusing to overwrite: {selection_output}")
    image_dir = args.dataset_root.expanduser() / f"fold_{args.fold}/images/fold{args.fold}"
    images = np.load(image_dir / "images.npy", mmap_mode="r", allow_pickle=False)
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    if len(images) != len(tissues):
        raise ValueError("Images and tissue labels must have matching lengths")
    if args.random:
        excluded = {idx for _, idx in read_selection(args.exclude_selection_csv)} if args.exclude_selection_csv else set()
        names = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in tissues]
        if not 1 <= len(set(names)) <= 20:
            raise ValueError("Expected 1..20 tissue groups")
        rng = np.random.default_rng(args.seed)
        selected = []
        for tissue in sorted(set(names)):
            candidates = [i for i, name in enumerate(names) if name == tissue and i not in excluded]
            if not candidates:
                raise ValueError(f"No alternative patch available for {tissue}")
            selected.append((tissue, int(rng.choice(candidates))))
    else:
        selected = read_selection(args.selection_csv)
    for tissue, idx in selected:
        if not 0 <= idx < len(images):
            raise ValueError(f"Invalid patch {idx}")
        actual = tissues[idx]
        actual = actual.decode("utf-8") if isinstance(actual, bytes) else str(actual)
        if actual != tissue:
            raise ValueError(f"Patch {idx}: expected {tissue}, found {actual}; check --fold")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 5, figsize=(15, 12.8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (tissue, idx) in zip(axes.flat, selected):
        rgb = np.asarray(images[idx]).clip(0, 255).astype(np.uint8)
        ax.imshow(rgb, interpolation="nearest")
        ax.text(0.5, -0.035, tissue.replace("_", " "), transform=ax.transAxes,
                ha="center", va="top", fontsize=13)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.04,
                        wspace=0.08, hspace=0.18)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)
    with selection_output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tissue", "patch"])
        writer.writerows(selected)
    print(f"Saved {len(selected)} full original patches: {args.output.resolve()}")


if __name__ == "__main__":
    main()
