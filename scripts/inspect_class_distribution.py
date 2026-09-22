"""Inspect class distributions and save confusion matrix heatmaps."""

import argparse
import csv
import sys
import re
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    """Resolve relative paths from the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def count_target_classes(target_maps, num_classes=6):
    """Count pixels and patches containing each class."""
    if num_classes < 1:
        raise ValueError("num_classes must be positive.")

    pixel_counts = np.zeros(num_classes, dtype=np.int64)
    patch_counts = np.zeros(num_classes, dtype=np.int64)
    total_patches = 0

    for labels in target_maps:
        # Accept PyTorch tensors and NumPy arrays.
        if hasattr(labels, "detach"):
            labels = labels.detach().cpu().numpy()

        labels = np.asarray(labels)

        if labels.ndim != 2 or labels.size == 0:
            raise ValueError(
                "Each target must be a nonempty 2D class map."
            )

        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(
                "Class maps must contain integer labels."
            )

        if labels.min() < 0 or labels.max() >= num_classes:
            raise ValueError(
                "Target class ID is outside the expected range."
            )

        counts = np.bincount(
            labels.ravel().astype(np.int64),
            minlength=num_classes,
        )

        pixel_counts += counts

        # A patch can contain multiple classes.
        patch_counts += counts > 0
        total_patches += 1

    if total_patches == 0:
        raise ValueError("No target maps were provided.")

    return {
        "total_patches": total_patches,
        "total_pixels": int(pixel_counts.sum()),
        "pixel_counts": pixel_counts,
        "patch_counts": patch_counts,
        "pixel_percent": pixel_counts / pixel_counts.sum() * 100,
        "patch_percent": patch_counts / total_patches * 100,
    }


def read_confusion_matrix(path):
    """Read true_class and predicted_0 ... predicted_K CSV columns."""
    with Path(path).open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []

        predicted_columns = [
            name
            for name in fields
            if name.startswith("predicted_")
        ]
        predicted_columns.sort(
            key=lambda name: int(
                name.removeprefix("predicted_")
            )
        )

        num_classes = len(predicted_columns)
        expected_columns = [
            f"predicted_{i}"
            for i in range(num_classes)
        ]

        if (
            num_classes == 0
            or predicted_columns != expected_columns
        ):
            raise ValueError(
                "Expected contiguous predicted_0 ... predicted_K columns."
            )

        if "true_class" not in fields:
            raise ValueError("Missing true_class column.")

        matrix = np.zeros(
            (num_classes, num_classes),
            dtype=np.int64,
        )
        seen_classes = set()

        for row in reader:
            class_id = int(row["true_class"])

            if (
                class_id in seen_classes
                or not 0 <= class_id < num_classes
            ):
                raise ValueError(
                    "Duplicate or invalid true_class row."
                )

            matrix[class_id] = [
                int(row[name])
                for name in predicted_columns
            ]
            seen_classes.add(class_id)

    if len(seen_classes) != num_classes or np.any(matrix < 0):
        raise ValueError(
            "Incomplete matrix or negative pixel counts."
        )

    return matrix


def summarize_confusion_row(matrix, class_id):
    """Calculate predicted destinations for one ground-truth class."""
    matrix = np.asarray(matrix)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square.")

    if (
        not np.issubdtype(matrix.dtype, np.integer)
        or np.any(matrix < 0)
    ):
        raise ValueError(
            "Confusion matrix must contain nonnegative integer counts."
        )

    if not 0 <= class_id < len(matrix):
        raise ValueError("Class ID is outside the matrix range.")

    counts = matrix[class_id].copy()
    total = int(counts.sum())

    # Percentages are undefined if this GT class is absent.
    if total:
        percentages = counts / total * 100
    else:
        percentages = np.full(len(counts), np.nan)

    return counts, percentages


def save_confusion_heatmaps(
    matrix,
    csv_path,
    output_dir,
    overwrite=False,
):
    """Save pixel-count and row-normalized percentage heatmaps."""
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    stem = Path(csv_path).stem

    count_path = output_dir / f"{stem}_counts.png"
    percent_path = output_dir / f"{stem}_row_percent.png"

    # Check both output paths before saving either figure.
    for path in (count_path, percent_path):
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"Already exists: {path}. "
                "Use --overwrite to replace it."
            )

    # Each row represents one ground-truth class.
    row_totals = matrix.sum(axis=1, keepdims=True)

    percentages = np.divide(
        matrix * 100.0,
        row_totals,
        out=np.full(matrix.shape, np.nan),
        where=row_totals != 0,
    )

    num_classes = len(matrix)
    labels = ["0 (BG)"] + [
        str(i) for i in range(1, num_classes)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    plots = (
        (matrix, count_path, False),
        (percentages, percent_path, True),
    )

    for values, path, normalized in plots:
        fig, ax = plt.subplots(
            figsize=(10, 8),
            layout="constrained",
        )

        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#eeeeee")

        vmax = (
            100
            if normalized
            else max(int(matrix.max()), 1)
        )

        image = ax.imshow(
            np.ma.masked_invalid(values),
            cmap=cmap,
            vmin=0,
            vmax=vmax,
        )

        # Display a count or percentage inside each cell.
        for row in range(num_classes):
            for col in range(num_classes):
                value = values[row, col]

                if not np.isfinite(value):
                    label = "N/A"
                elif normalized:
                    label = f"{value:.1f}%"
                else:
                    label = f"{int(value):,}"

                text_color = (
                    "white"
                    if value > vmax * 0.5
                    else "black"
                )

                ax.text(
                    col,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=text_color,
                )

        ax.set_xticks(
            range(num_classes),
            labels=labels,
        )
        ax.set_yticks(
            range(num_classes),
            labels=labels,
        )

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Ground-truth class")

        if normalized:
            title = (
                "TP confusion matrix — "
                "percentage within each GT class"
            )
        else:
            title = "TP confusion matrix — pixel counts"

        ax.set_title(title)

        # Extract the experiment name from the analysis filename.
        experiment_name = re.sub(
            r"_(best|last)_fold\d+_tp_confusion_matrix$",
            "",
            stem,
        )

        fig.suptitle(
            experiment_name,
            fontsize=12,
            fontweight="bold",
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Percent (%)" if normalized else "Pixels",
        )

        fig.savefig(
            path,
            dpi=200,
            facecolor="white",
        )
        plt.close(fig)

        print(f"Saved: {path}")

    return count_path, percent_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    commands = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # Command 1: inspect class distributions in Dataset targets.
    distribution = commands.add_parser("distribution")
    distribution.add_argument(
        "--fold",
        type=int,
        required=True,
        choices=(1, 2, 3),
    )
    distribution.add_argument(
        "--dataset-root",
        type=Path,
        default=Path.home() / "datasets" / "PanNuke",
    )
    distribution.add_argument(
        "--num-classes",
        type=int,
        default=6,
    )

    # Command 2: inspect a confusion row and save full heatmaps.
    confusion = commands.add_parser("confusion")
    confusion.add_argument(
        "--csv",
        type=Path,
        required=True,
    )
    confusion.add_argument(
        "--class-id",
        type=int,
        required=True,
    )
    confusion.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/figures"),
    )
    confusion.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if args.command == "distribution":
        sys.path.insert(0, str(PROJECT_ROOT / "src"))

        from pannuke_nuclear.data import PanNukeNuclearDataset
        from tqdm import tqdm

        root = args.dataset_root.expanduser()
        fold = args.fold

        dataset = PanNukeNuclearDataset(
            image_path=str(
                root / f"fold_{fold}/images/fold{fold}/images.npy"
            ),
            mask_path=str(
                root / f"fold_{fold}/masks/fold{fold}/masks.npy"
            ),
        )

        # Use the same overlap handling and cropping as training.
        target_maps = (
            dataset[index][1]["tp"]
            for index in tqdm(
                range(len(dataset)),
                desc=f"Fold {fold}",
                unit="patch",
            )
        )

        result = count_target_classes(
            target_maps,
            num_classes=args.num_classes,
        )

        print(
            f"Fold: {fold} | "
            f"Patches: {result['total_patches']:,} | "
            f"Target pixels: {result['total_pixels']:,}"
        )
        print(
            "Class | Pixels | % of all pixels | "
            "Patches containing class | % of patches"
        )

        for class_id in range(args.num_classes):
            print(
                f"{class_id:5d} | "
                f"{result['pixel_counts'][class_id]:10,d} | "
                f"{result['pixel_percent'][class_id]:15.4f} | "
                f"{result['patch_counts'][class_id]:24,d} | "
                f"{result['patch_percent'][class_id]:12.2f}"
            )

    else:
        csv_path = project_path(args.csv)
        output_dir = project_path(args.output_dir)

        matrix = read_confusion_matrix(csv_path)

        counts, percentages = summarize_confusion_row(
            matrix,
            class_id=args.class_id,
        )

        print(
            f"GT class: {args.class_id} | "
            f"GT pixels: {counts.sum():,}"
        )
        print(
            "Predicted class | Pixels | % of this GT class"
        )

        for class_id, (count, percent) in enumerate(
            zip(counts, percentages)
        ):
            fraction = (
                f"{percent:.2f}"
                if np.isfinite(percent)
                else "N/A"
            )

            print(
                f"{class_id:15d} | "
                f"{count:10,d} | "
                f"{fraction:>18}"
            )

        save_confusion_heatmaps(
            matrix,
            csv_path,
            output_dir,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()