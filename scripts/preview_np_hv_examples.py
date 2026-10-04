"""Render five high-bPQ examples: original, NP, and paired GT/predicted H/V maps."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def select_examples(rows, count=5, min_instances=5):
    eligible = []
    for row in rows:
        if not row["pq"].strip():
            continue
        score = float(row["pq"])
        if not math.isfinite(score):
            continue
        if min(int(row["gt_instances"]), int(row["pred_instances"])) < min_instances:
            continue
        eligible.append({"patch": int(row["patch"]), "tissue": row["tissue"], "bPQ": score,
                         "gt_instances": int(row["gt_instances"]), "pred_instances": int(row["pred_instances"])})
    chosen, seen = [], set()
    for row in sorted(eligible, key=lambda r: (-r["bPQ"], -r["gt_instances"], r["patch"])):
        if row["tissue"] in seen:
            continue
        chosen.append(row)
        seen.add(row["tissue"])
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Only {len(chosen)} tissues meet the selection criteria; requested {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size used for the original evaluation")
    parser.add_argument("--min-instances", type=int, default=5)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.min_instances < 1:
        parser.error("Batch size and minimum instance count must be positive")
    evaluation = args.evaluation_dir.expanduser().resolve()
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete" or summary["partial"]:
        raise ValueError("Use a completed full evaluation")
    if summary["protocol"]["precision"] != "float32":
        raise ValueError("Use the float32 evaluation")
    with (evaluation / "per_patch.csv").open(newline="", encoding="utf-8-sig") as handle:
        selected = select_examples(list(csv.DictReader(handle)), min_instances=args.min_instances)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything
    from pannuke_nuclear.instance_postprocessing import postprocess, load_official_processor
    from pannuke_nuclear.instance_metrics import pq_statistics

    checkpoint = torch.load(Path(summary["checkpoint"]), map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("model_mode") != "fast" or checkpoint["epoch"] != summary["epoch"]:
        raise ValueError("Checkpoint and evaluation metadata differ")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the existing CUDA environment")
    seed_everything(config["seed"])
    fold = summary["protocol"]["fold"]
    root = (args.dataset_root or Path(summary["protocol"]["dataset_root"])).expanduser()
    image_dir = root / f"fold_{fold}/images/fold{fold}"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / f"fold_{fold}/masks/fold{fold}/masks.npy")
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    if len(dataset) != summary["patches"] or len(tissues) != len(dataset):
        raise ValueError("Dataset does not match evaluation")
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    processor = load_official_processor()
    rendered = []
    with torch.inference_mode():
        for row in selected:
            idx = row["patch"]
            tissue = tissues[idx]
            tissue = tissue.decode() if isinstance(tissue, bytes) else str(tissue)
            if tissue != row["tissue"]:
                raise ValueError(f"Tissue mismatch at patch {idx}")
            start = idx // args.batch_size * args.batch_size
            batch = [dataset[i] for i in range(start, min(start + args.batch_size, len(dataset)))]
            j = idx - start
            images = torch.stack([item[0] for item in batch])
            predictions = model(images.cuda())
            prob = predictions["np"].float().softmax(1)[j, 1].cpu().numpy()
            hv = predictions["hv"].float()[j].permute(1, 2, 0).cpu().numpy()
            types = predictions["tp"].float().softmax(1)[j].permute(1, 2, 0).cpu().numpy()
            pred_inst, _, _ = postprocess(prob, hv, types, processor)
            binary = pq_statistics(batch[j][1]["instance"].numpy(), pred_inst)
            if binary["pq"] is None or not math.isclose(binary["pq"], row["bPQ"], abs_tol=1e-6):
                raise ValueError(f"Recomputed bPQ differs for patch {idx}; verify checkpoint, batch size and processing settings")
            rgb = images[j].permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
            gt_hv = batch[j][1]["hv"].permute(1, 2, 0).numpy().copy()
            if gt_hv.shape != hv.shape or not np.isfinite(gt_hv).all():
                raise ValueError("Expected finite, aligned GT and predicted H/V maps")
            rendered.append((row, rgb, prob.copy(), hv.copy(), gt_hv))
    # One symmetric color scale shared by GT and predicted H/V across all examples.
    scale = max(1.0, max(float(np.abs(m).max()) for _, _, _, hv, gt_hv in rendered for m in (hv, gt_hv)))
    for row, rgb, prob, hv, gt_hv in rendered:
        fig, axes = plt.subplots(2, 3, figsize=(12, 8.5))
        axes[0, 0].imshow(rgb)
        axes[1, 0].imshow(prob >= 0.5, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for ax, values in [(axes[0, 1], gt_hv[..., 0]), (axes[1, 1], hv[..., 0]),
                           (axes[0, 2], gt_hv[..., 1]), (axes[1, 2], hv[..., 1])]:
            heatmap = ax.imshow(values, cmap="coolwarm", vmin=-scale, vmax=scale, interpolation="nearest")
        for ax, title in zip(axes.flat, ["Original (central crop)", "H GT", "V GT",
                                        "Predicted NP mask (>= 0.5)", "H Prediction", "V Prediction"]):
            ax.set_title(title, fontsize=11)
            ax.axis("off")
        fig.suptitle(f"{row['tissue']} | Patch {row['patch']} | Fold {fold} | Epoch {checkpoint['epoch']} | Patch bPQ {row['bPQ']:.4f}", fontsize=12)
        fig.subplots_adjust(left=0.03, right=0.90, top=0.89, bottom=0.12, wspace=0.10, hspace=0.22)
        color_axis = fig.add_axes([0.935, 0.20, 0.012, 0.55])
        fig.colorbar(heatmap, cax=color_axis, label="H/V offset (shared scale)")
        fig.text(0.5, 0.035, "Selected high-scoring example. NP is shown before post-processing.\nGT and predicted H/V share the same scale; predictions are unmasked.",
                 ha="center", fontsize=9)
        filename = f"{row['tissue']}_p{row['patch']:04d}_np_hv.png"
        fig.savefig(output / filename, dpi=200)
        plt.close(fig)
        row["figure"] = filename
        print(f"Saved: {output / filename}")
    with (output / "selection.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)


if __name__ == "__main__":
    main()
