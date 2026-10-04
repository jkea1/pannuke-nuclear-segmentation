"""Plot an instance confusion CSV: GT-row percentages and unmatched counts."""
import argparse
import csv
from pathlib import Path

import numpy as np


def load_confusion(path):
    columns = ["predicted_0_or_unmatched", *[f"predicted_{i}" for i in range(1, 6)]]
    matrix = np.zeros((6, 6), dtype=np.int64)
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            label = int(row["true_class_or_unmatched"])
            if label not in range(6) or label in seen:
                raise ValueError("Expected one row each for unmatched (0) and classes 1..5")
            matrix[label] = [int(row[column]) for column in columns]
            seen.add(label)
    if seen != set(range(6)) or (matrix < 0).any() or matrix[0, 0] != 0:
        raise ValueError("Invalid instance confusion matrix: require six rows, nonnegative counts, and [0,0]=0")
    return matrix


def row_percentages(matrix):
    counts = matrix[1:]
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts * 100.0, totals, out=np.full(counts.shape, np.nan), where=totals != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="instance_type_confusion.csv")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG, PDF or SVG")
    parser.add_argument("--title", default="Instance-type confusion matrix")
    parser.add_argument("--highlight-class", type=int, choices=range(1, 6), default=None,
                        help="Optional GT class to highlight; no highlight by default")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite: {args.output}")
    matrix = load_confusion(args.input)
    percentages = row_percentages(matrix)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(12, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=(30, 1), height_ratios=(5, 1),
                           left=0.20, right=0.89, top=0.83, bottom=0.15, hspace=0.12, wspace=0.1)
    ax = fig.add_subplot(grid[0, 0])
    cax = fig.add_subplot(grid[0, 1])
    extra = fig.add_subplot(grid[1, 0])
    heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    colorbar = fig.colorbar(heatmap, cax=cax)
    colorbar.set_label("% within GT class")
    labels = ["Unmatched", *[f"Class {i}" for i in range(1, 6)]]
    ax.set_xticks(range(6), labels, fontsize=10)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Predicted type / unmatched", labelpad=6)
    ax.set_yticks(range(5), [f"Class {i}\n(n = {matrix[i].sum():,})" for i in range(1, 6)])
    ax.set_ylabel("Ground truth", labelpad=15)
    ax.tick_params(length=0, pad=9)
    for i in range(5):
        for j in range(6):
            pct = percentages[i, j]
            label = f"{matrix[i + 1, j]:,}\n{pct:.1f}%" if np.isfinite(pct) else "0\nN/A"
            ax.text(j, i, label, ha="center", va="center", fontsize=11,
                    color="white" if pct >= 55 else "#172a43")
    ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    if args.highlight_class is not None:
        ax.add_patch(Rectangle((-0.5, args.highlight_class - 1.5), 6, 1,
                               fill=False, edgecolor="#de791d", linewidth=3, clip_on=False))
    extra.imshow(np.zeros((1, 6)), cmap="Greys", vmin=0, vmax=1, aspect="auto")
    extra.set_xticks([])
    extra.set_yticks([0], ["No matching GT\n(extra detections)"])
    extra.tick_params(length=0, pad=9)
    for j in range(6):
        extra.text(j, 0, "N/A" if j == 0 else f"{matrix[0, j]:,}", ha="center", va="center", fontsize=12)
    for panel in (ax, extra):
        for spine in panel.spines.values():
            spine.set_visible(False)
    fig.suptitle(args.title, fontsize=17, y=0.96)
    fig.text(0.5, 0.91, "Cells: instance count and percentage within each GT class", ha="center", fontsize=11)
    footer = ("Unmatched column: no predicted match. Bottom strip: extra predictions (counts only).\n"
              "Unmatched is not a background type.")
    if args.highlight_class is not None:
        footer += " Orange outline highlights the selected GT class."
    fig.text(0.5, 0.065, footer,
             ha="center", fontsize=10, linespacing=1.6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    plt.close(fig)
    print(f"Saved: {args.output.resolve()}")
    if args.highlight_class is not None:
        label = args.highlight_class
        print(f"Class {label}: GT={matrix[label].sum()}, unmatched={matrix[label, 0]}, "
              f"correctly detected and typed={matrix[label, label]}")


if __name__ == "__main__":
    main()
