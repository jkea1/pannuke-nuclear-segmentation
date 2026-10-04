"""Select high-mPQ, instance-rich tissue examples and render a 5-column grid."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def select_patches(rows):
    grouped = {}
    for row in rows:
        if not row["mPQ"].strip():
            continue
        score = float(row["mPQ"])
        if not math.isfinite(score):
            continue
        item = {"tissue": row["tissue"], "patch": int(row["patch"]), "mPQ": score,
                "gt_instances": int(row["gt_instances"]), "pred_instances": int(row["pred_instances"])}
        grouped.setdefault(item["tissue"], []).append(item)
    chosen, candidates = [], []
    for tissue in sorted(grouped):
        top = sorted(grouped[tissue], key=lambda r: (-r["mPQ"], r["patch"]))[:3]
        winner = min(top, key=lambda r: (-r["pred_instances"], -r["mPQ"], r["patch"]))
        chosen.append(winner)
        candidates.extend({**r, "mpq_rank": rank, "selected": int(r["patch"] == winner["patch"])}
                          for rank, r in enumerate(top, 1))
    return chosen, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", required=True, type=Path,
                        help="Completed full evaluation containing summary.json and per_patch.csv")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=8, help="Use the batch size of the source evaluation")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    evaluation = args.evaluation_dir.expanduser().resolve()
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    if summary["status"] != "complete" or summary["partial"]:
        raise ValueError("Use a completed full evaluation")
    if summary["protocol"]["precision"] != "float32":
        raise ValueError("Use a float32 evaluation for this float32 preview script")
    with (evaluation / "per_patch.csv").open(newline="", encoding="utf-8-sig") as handle:
        chosen, candidates = select_patches(list(csv.DictReader(handle)))
    if not chosen or len(chosen) > 20:
        raise ValueError("Expected 1..20 tissues with valid patch mPQ")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)

    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from skimage.segmentation import find_boundaries
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything
    from pannuke_nuclear.instance_postprocessing import postprocess, load_official_processor
    from pannuke_nuclear.instance_metrics import evaluate_patch, mean_present

    checkpoint_path = Path(summary["checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    fold = summary["protocol"]["fold"]
    if config.get("model_mode") != "fast" or checkpoint["epoch"] != summary["epoch"]:
        raise ValueError("Checkpoint does not match evaluation metadata")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the existing CUDA training environment")
    seed_everything(config["seed"])
    root = (args.dataset_root or Path(summary["protocol"]["dataset_root"])).expanduser()
    image_dir = root / f"fold_{fold}/images/fold{fold}"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / f"fold_{fold}/masks/fold{fold}/masks.npy")
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    if len(dataset) != summary["patches"] or len(tissues) != len(dataset):
        raise ValueError("Dataset size does not match evaluation")
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    processor = load_official_processor()
    # Bright cool colors contrast with pink/red H&E; retain a distinct type legend.
    colors = ["#eeeeee", "#00FFFF", "#7FFF00", "#0080FF", "#FFFF00", "#A970FF"]
    from matplotlib.colors import to_rgb
    palette = np.array([to_rgb(c) for c in colors], dtype=np.float32)
    fig, axes = plt.subplots(4, 5, figsize=(17, 15))
    for ax in axes.flat:
        ax.axis("off")
    with torch.inference_mode():
        for ax, row in zip(axes.flat, chosen):
            idx = row["patch"]
            tissue = tissues[idx]
            tissue = tissue.decode() if isinstance(tissue, bytes) else str(tissue)
            if tissue != row["tissue"]:
                raise ValueError(f"Tissue mismatch for patch {idx}")
            # Reuse the batch context of the recorded evaluation.
            start = idx // args.batch_size * args.batch_size
            batch = [dataset[i] for i in range(start, min(start + args.batch_size, len(dataset)))]
            j = idx - start
            images = torch.stack([item[0] for item in batch])
            predictions = model(images.cuda())
            np_prob = predictions["np"].float().softmax(1)[j, 1].cpu().numpy()
            hv = predictions["hv"].float()[j].permute(1, 2, 0).cpu().numpy()
            tp_prob = predictions["tp"].float().softmax(1)[j].permute(1, 2, 0).cpu().numpy()
            pred_inst, pred_type, objects = postprocess(np_prob, hv, tp_prob, processor)
            targets = batch[j][1]
            _, classes, _ = evaluate_patch(targets["instance"].numpy(), targets["tp"].numpy(), pred_inst, pred_type)
            score = mean_present([c["pq"] for c in classes])
            if score is None or not math.isclose(score, row["mPQ"], abs_tol=1e-6) or len(objects) != row["pred_instances"]:
                raise ValueError(f"Recomputed result differs from recorded evaluation for patch {idx}; check checkpoint, batch settings and post-processing")
            rgb = images[j].permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
            ax.imshow(rgb)
            overlay = np.zeros((*pred_inst.shape, 4), dtype=np.float32)
            overlay[..., :3] = palette[pred_type]
            overlay[..., 3] = (pred_inst > 0) * 0.45
            ax.imshow(overlay, interpolation="nearest")
            boundaries = find_boundaries(np.pad(pred_inst, 1), mode="inner")[1:-1, 1:-1]
            outlines = np.zeros_like(overlay)
            outlines[..., :3] = palette[pred_type]
            outlines[..., 3] = boundaries
            ax.imshow(outlines, interpolation="nearest")
            ax.text(0.5, -0.035, f"{tissue}\nPatch mPQ {score:.4f} | Pred. instances {len(objects)}\nPatch {idx}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=10)
            print(f"{tissue}: patch {idx}, mPQ={score:.4f}, predicted instances={len(objects)}")
    fig.suptitle(f"Selected tissue examples | Fold {fold} | Epoch {checkpoint['epoch']}", fontsize=18, y=0.98)
    fig.text(0.5, 0.95, "Per tissue: top 3 patches by mPQ, then highest predicted-instance count", ha="center", fontsize=11)
    fig.legend(handles=[Patch(facecolor=colors[c], edgecolor="#444444", label=f"Class {c}") for c in range(1, 6)],
               loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=5)
    fig.text(0.5, 0.015, "Selected high-scoring examples, not representative samples. Labels show patch mPQ, not tissue-average mPQ.", ha="center", fontsize=10)
    fig.subplots_adjust(left=0.025, right=0.975, top=0.91, bottom=0.12, hspace=0.45, wspace=0.08)
    fig.savefig(output / "tissue_top3_instance_overlays_5x4.png", dpi=200)
    plt.close(fig)
    with (output / "selection.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
