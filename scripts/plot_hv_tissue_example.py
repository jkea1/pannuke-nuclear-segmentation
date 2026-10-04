"""Render one tissue example selected from evaluate_hv.py outputs."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def choose_example(rows, tissue, selection):
    candidates = []
    for row in rows:
        if row["tissue"] == tissue and int(row["foreground_pixels"]) > 0:
            score = float(row["squared_error_foreground"]) / (2 * int(row["foreground_pixels"]))
            candidates.append({"patch": int(row["patch"]), "hv_mse_gt": score,
                               "hv_msge": float(row["hv_msge"])})
    if not candidates:
        raise ValueError(f"No GT-nucleus-present patches for {tissue}")
    target = min(r["hv_mse_gt"] for r in candidates) if selection == "best" else float(np.median([r["hv_mse_gt"] for r in candidates]))
    return min(candidates, key=lambda r: (abs(r["hv_mse_gt"] - target), r["patch"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hv-evaluation-dir", required=True, type=Path)
    parser.add_argument("--tissue", default="Bladder")
    parser.add_argument("--selection", choices=("median", "best"), default="median")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    source = args.hv_evaluation_dir.expanduser().resolve()
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete":
        raise ValueError("HV evaluation must be complete")
    with (source / "per_patch_hv.csv").open(newline="", encoding="utf-8-sig") as handle:
        chosen = choose_example(list(csv.DictReader(handle)), args.tissue, args.selection)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything
    from evaluate_hv import error_sums

    checkpoint = torch.load(Path(summary["checkpoint"]), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    fold = summary["fold"]
    if config.get("model_mode") != "fast" or checkpoint["epoch"] != summary["epoch"]:
        raise ValueError("Checkpoint does not match the HV evaluation")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the existing CUDA environment")
    seed_everything(config["seed"])
    root = (args.dataset_root or Path(config.get("dataset_root", str(Path.home() / "datasets/PanNuke")))).expanduser()
    image_dir = root / f"fold_{fold}/images/fold{fold}"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / f"fold_{fold}/masks/fold{fold}/masks.npy")
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    idx = chosen["patch"]
    if len(dataset) != summary["total_patches"] or len(tissues) != len(dataset):
        raise ValueError("Dataset size differs from evaluation")
    actual = tissues[idx]
    actual = actual.decode() if isinstance(actual, bytes) else str(actual)
    if actual != args.tissue:
        raise ValueError("Tissue label does not match the selected patch")
    batch_size = summary["batch_size"]
    start = idx // batch_size * batch_size
    batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
    images = torch.stack([item[0] for item in batch])
    j = idx - start
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    with torch.inference_mode():
        prediction = model(images.cuda())
        prob = prediction["np"].float().softmax(1)[j, 1].cpu().numpy()
        hv = prediction["hv"].float()[j].cpu().numpy()
    gt_hv = batch[j][1]["hv"].numpy()
    fg = batch[j][1]["np"].numpy() == 1
    if hv.shape != (2, 164, 164) or gt_hv.shape != hv.shape:
        raise ValueError("Expected aligned central 164x164 H/V maps")
    sums = error_sums(hv, gt_hv, fg)
    score = sums["squared_error_foreground"] / (2 * sums["foreground_pixels"])
    if not np.isclose(score, chosen["hv_mse_gt"], rtol=1e-5, atol=1e-7):
        raise ValueError("Recomputed HV MSE differs from saved result; verify checkpoint and dataset")
    rgb = images[j].permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
    scale = max(1.0, float(np.abs(gt_hv).max()), float(np.abs(hv).max()))
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
    axes[0, 0].imshow(rgb)
    axes[1, 0].imshow(prob >= 0.5, cmap="gray", vmin=0, vmax=1)
    for channel in range(2):
        axes[0, channel + 1].imshow(gt_hv[channel], cmap="coolwarm", vmin=-scale, vmax=scale, interpolation="nearest")
        heatmap = axes[1, channel + 1].imshow(hv[channel], cmap="coolwarm", vmin=-scale, vmax=scale, interpolation="nearest")
    for ax, title in zip(axes.flat, ["Original (central crop)", "H GT", "V GT", "Predicted NP mask (>= 0.5)", "H Prediction", "V Prediction"]):
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{args.tissue} | Fold {fold} | Patch {idx} | Epoch {summary['epoch']}\n"
                 f"Patch HV MSE (GT nuclei): {score:.6f} | Patch MSGE: {chosen['hv_msge']:.6f}", fontsize=12)
    fig.subplots_adjust(left=0.03, right=0.90, top=0.87, bottom=0.12, wspace=0.1, hspace=0.22)
    fig.colorbar(heatmap, cax=fig.add_axes([0.935, 0.20, 0.012, 0.55]), label="H/V offset (shared scale)")
    description = "Nearest to median patch HV MSE" if args.selection == "median" else "Lowest patch HV MSE"
    fig.text(0.5, 0.035, f"{description} within GT nucleus regions for this tissue.\n"
             "Patch metrics are not tissue averages. GT and predictions share a color scale; predictions are unmasked.", ha="center", fontsize=9)
    filename = f"{args.tissue}_p{idx:04d}_hv_{args.selection}_2x3.png"
    fig.savefig(output / filename, dpi=200)
    plt.close(fig)
    (output / "selection.json").write_text(json.dumps({**chosen, "tissue": args.tissue, "selection": args.selection,
        "figure": filename, "checkpoint": summary["checkpoint"], "fold": fold}, indent=2), encoding="utf-8")
    print(f"Saved: {output / filename}")


if __name__ == "__main__":
    main()
