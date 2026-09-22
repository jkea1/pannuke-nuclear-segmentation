import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOSS_PANELS = (
    ("np_ce_loss", "NP cross-entropy loss"),
    ("np_dice_loss", "NP Dice loss"),
    ("tp_ce_loss", "TP cross-entropy loss"),
    ("tp_dice_loss", "TP Dice loss"),
    ("hv_mse_loss", "HV MSE loss"),
    ("hv_msge_loss", "HV MSGE loss"),
)

REQUIRED_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_np_dice",
    "val_tp_macro_f1",
) + tuple(
    f"{split}_{name}"
    for name, _ in LOSS_PANELS
    for split in ("train", "val")
)

TRAIN_COLOR = "#0072B2"
VAL_COLOR = "#D55E00"
CHECKPOINT_COLOR = "#555555"

def project_path(value):
    """Resolve relative paths from the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path

def load_metrics(path):
    """Read numeric metrics and check epoch records."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)

        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Missing CSV columns: {', '.join(sorted(missing))}"
            )

        rows = []

        for line_number, row in enumerate(reader, start=2):
            try:
                values = {
                    key: float(row[key])
                    for key in REQUIRED_COLUMNS
                }
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid numeric value on CSV line {line_number}."
                ) from error

            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(
                    f"Non-finite metric on CSV line {line_number}."
                )

            if (
                values["epoch"] < 1
                or not values["epoch"].is_integer()
            ):
                raise ValueError(
                    f"Invalid epoch on CSV line {line_number}."
                )

            values["epoch"] = int(values["epoch"])
            rows.append(values)

    if not rows:
        raise ValueError("The CSV contains no epoch records.")

    rows.sort(key=lambda row: row["epoch"])

    if len({row["epoch"] for row in rows}) != len(rows):
        raise ValueError("The CSV contains duplicate epochs.")

    return rows

def infer_run_name(path):
    """Remove the metrics suffix from the CSV filename."""
    for suffix in (
        "_epoch_metrics_restored",
        "_epoch_metrics",
    ):
        if path.stem.endswith(suffix):
            return path.stem[:-len(suffix)]

    return path.stem

def format_axis(ax, epochs, best_epoch):
    """Apply shared formatting and mark the selected checkpoint."""
    ax.axvline(
        best_epoch,
        color=CHECKPOINT_COLOR,
        linestyle="--",
        linewidth=1,
        label=f"Min. val loss: epoch {best_epoch}",
    )
    ax.set_xlabel("Epoch")
    ax.set_xlim(min(epochs) - 0.5, max(epochs) + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

def plot_loss_pair(ax, rows, train_key, val_key, title):
    """Plot training and validation losses on the same axis."""
    epochs = [row["epoch"] for row in rows]

    ax.plot(
        epochs,
        [row[train_key] for row in rows],
        color=TRAIN_COLOR,
        label="Training",
    )
    ax.plot(
        epochs,
        [row[val_key] for row in rows],
        color=VAL_COLOR,
        label="Validation",
    )
    ax.set(title=title, ylabel="Loss")
    ax.set_ylim(bottom=0)

def save_figure(fig, path):
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")

def plot_training_summary(rows, run_name, best_epoch, output_path):
    """Plot total loss and validation NP/TP scores."""
    epochs = [row["epoch"] for row in rows]
    selected = next(
        row for row in rows if row["epoch"] == best_epoch
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.5),
        layout="constrained",
    )

    plot_loss_pair(
        axes[0],
        rows,
        "train_loss",
        "val_loss",
        "Total loss",
    )

    for ax, key, title in zip(
        axes[1:],
        ("val_np_dice", "val_tp_macro_f1"),
        ("Validation NP Dice", "Validation TP macro F1"),
    ):
        ax.plot(
            epochs,
            [row[key] for row in rows],
            color=VAL_COLOR,
            label="Validation",
        )
        ax.scatter(
            [best_epoch],
            [selected[key]],
            color=CHECKPOINT_COLOR,
            s=25,
            zorder=3,
        )
        ax.set(
            title=title,
            ylabel="Score",
            ylim=(0, 1),
        )

    for ax in axes:
        format_axis(ax, epochs, best_epoch)

    fig.suptitle(run_name, fontsize=12)
    save_figure(fig, output_path)

def plot_branch_losses(rows, run_name, best_epoch, output_path):
    """Plot all six loss components with separate y-axis scales."""
    epochs = [row["epoch"] for row in rows]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8),
        layout="constrained",
    )

    for ax, (name, title) in zip(axes.flat, LOSS_PANELS):
        plot_loss_pair(
            ax,
            rows,
            f"train_{name}",
            f"val_{name}",
            title,
        )
        format_axis(ax, epochs, best_epoch)

    fig.suptitle(
        f"{run_name}\nBranch losses",
        fontsize=12,
    )
    save_figure(fig, output_path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--csv",
        required=True,
        help="Path to the epoch metrics CSV.",
    )
    parser.add_argument(
        "--run-name",
        help="Override the run name inferred from the CSV filename.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/figures",
        help="Directory for the two output figures.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing figures.",
    )

    args = parser.parse_args()

    csv_path = project_path(args.csv)
    rows = load_metrics(csv_path)
    run_name = args.run_name or infer_run_name(csv_path)

    if not run_name or any(
        char in run_name for char in '/\\:*?"<>|'
    ):
        raise ValueError(
            "Run name must be a valid filename without path separators."
        )

    output_dir = project_path(args.output_dir)

    summary_path = output_dir / f"{run_name}_training_curves.png"
    branch_path = output_dir / f"{run_name}_branch_loss_curves.png"

    # Check both paths before writing either figure.
    for path in (summary_path, branch_path):
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {path}. "
                "Use --overwrite to replace it."
            )

    # Match minimum-validation-loss checkpoint selection.
    # Rows are sorted, so ties retain the earliest epoch.
    best = min(rows, key=lambda row: row["val_loss"])
    best_epoch = best["epoch"]

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_training_summary(
        rows, run_name, best_epoch, summary_path
    )
    plot_branch_losses(
        rows, run_name, best_epoch, branch_path
    )

    print(f"Plotted epochs: {len(rows)}")
    print(
        f"Selected epoch: {best_epoch} | "
        f"Validation loss: {best['val_loss']:.6f}"
    )


if __name__ == "__main__":
    main()