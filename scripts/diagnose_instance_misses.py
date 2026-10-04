"""Inspect GT instance misses by class using fixed predictions; no threshold tuning."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def region_diagnostics(region, np_probability, pred_inst):
    area = int(region.sum())
    ids, intersections = np.unique(pred_inst[region], return_counts=True)
    best_id, best_iou = 0, 0.0
    for identity, intersection in zip(ids, intersections):
        if identity == 0:
            continue
        union = area + int((pred_inst == identity).sum()) - int(intersection)
        iou = float(intersection / union)
        if iou > best_iou:
            best_id, best_iou = int(identity), iou
    return {
        "gt_area": area,
        "np_gt_coverage": float((np_probability[region] >= 0.5).mean()),
        "mean_np_probability_on_gt": float(np_probability[region].mean()),
        "postprocessed_gt_coverage": float((pred_inst[region] > 0).mean()),
        "overlapping_pred_instances": int((ids > 0).sum()),
        "best_pred_id": best_id,
        "max_pred_iou": best_iou,
    }


def summarize_class(rows, class_id):
    selected = [r for r in rows if r["class_id"] == class_id]
    misses = [r for r in selected if not r["matched"]]
    matched = [r for r in selected if r["matched"]]
    return {"class_id": class_id, "gt_instances": len(selected),
            "unmatched_instances": len(misses),
            "unmatched_fraction": len(misses) / len(selected) if selected else None,
            "matched_correct_type": sum(r["matched_pred_type"] == class_id for r in matched),
            "matched_wrong_type": sum(r["matched_pred_type"] != class_id for r in matched),
            "unmatched_with_zero_raw_np_coverage": sum(r["np_gt_coverage"] == 0 for r in misses),
            "mean_raw_np_coverage_of_unmatched": float(np.mean([r["np_gt_coverage"] for r in misses])) if misses else None,
            "mean_postprocessed_gt_coverage_of_unmatched": float(np.mean([r["postprocessed_gt_coverage"] for r in misses])) if misses else None,
            "mean_max_iou_of_unmatched": float(np.mean([r["max_pred_iou"] for r in misses])) if misses else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--classes", nargs="+", type=int, choices=range(1, 6), default=[1, 2, 3, 4, 5])
    parser.add_argument("--examples-per-class", type=int, default=20,
                        help="Maximum random unmatched-instance figures for each selected class")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.examples_per_class < 1:
        parser.error("--examples-per-class must be positive")
    class_ids = sorted(set(args.classes))

    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything
    from pannuke_nuclear.instance_metrics import match_instances
    from pannuke_nuclear.instance_postprocessing import postprocess, load_official_processor
    from preview_instance_overlays import boundary_overlay

    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config["test_fold"] != 3 or config.get("model_mode") != "fast":
        raise ValueError("Expected Fold 3 test checkpoint in fast mode")
    if len({config['train_fold'], config['val_fold'], config['test_fold']}) != 3:
        raise ValueError("Train, validation and test folds must differ")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the existing CUDA environment")
    seed_everything(config["seed"])
    root = (args.dataset_root or Path(config.get("dataset_root", str(Path.home() / "datasets/PanNuke")))).expanduser()
    image_dir = root / "fold_3/images/fold3"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / "fold_3/masks/fold3/masks.npy")
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    if len(tissues) != len(dataset):
        raise ValueError("Tissue labels and dataset length differ")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    processor = load_official_processor()
    rngs = {c: np.random.default_rng(np.random.SeedSequence([args.seed, c])) for c in class_ids}
    rows = []
    examples = {c: [] for c in class_ids}
    missed_counts = dict.fromkeys(class_ids, 0)
    offset = 0
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=f"Diagnose GT classes {class_ids} | test Fold 3"):
            # Infer all patches in the batch to retain the full evaluation's batch composition.
            selected = list(range(len(images)))
            if selected:
                predictions = model(images[selected].cuda())
                probs = predictions["np"].float().softmax(1)[:, 1].cpu().numpy()
                hvs = predictions["hv"].float().permute(0, 2, 3, 1).cpu().numpy()
                types = predictions["tp"].float().softmax(1).permute(0, 2, 3, 1).cpu().numpy()
                for k, j in enumerate(selected):
                    idx = offset + j
                    gt = targets["instance"][j].numpy()
                    gt_type = targets["tp"][j].numpy()
                    if gt.shape != (164, 164) or probs[k].shape != gt.shape:
                        raise ValueError("Expected central 164x164 aligned maps")
                    pred, pred_type, _ = postprocess(probs[k], hvs[k], types[k], processor)
                    pairs, _, _ = match_instances(gt, pred)
                    matched = {g: p for g, p, _ in pairs}
                    tissue = tissues[idx]
                    tissue = tissue.decode() if isinstance(tissue, bytes) else str(tissue)
                    for identity in np.unique(gt[np.isin(gt_type, class_ids)]):
                        if identity == 0:
                            continue
                        region = gt == identity
                        class_id = int(gt_type[region][0])
                        matched_pred_type = int(pred_type[pred == matched[identity]][0]) if identity in matched else 0
                        row = {"patch": idx, "tissue": tissue, "class_id": class_id, "gt_instance_id": int(identity),
                               "matched_pred_type": matched_pred_type,
                               "matched": int(identity in matched), **region_diagnostics(region, probs[k], pred)}
                        rows.append(row)
                        if identity in matched:
                            continue
                        missed_counts[class_id] += 1
                        missed_count = missed_counts[class_id]
                        slot = missed_count - 1 if missed_count <= args.examples_per_class else int(rngs[class_id].integers(missed_count))
                        if slot < args.examples_per_class:
                            rgb = images[j].permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
                            item = (row, rgb, gt.copy(), probs[k].copy(), pred.copy())
                            if slot == len(examples[class_id]):
                                examples[class_id].append(item)
                            else:
                                examples[class_id][slot] = item
            offset += len(images)
    fields = ["patch", "tissue", "class_id", "gt_instance_id", "matched", "matched_pred_type", "gt_area", "np_gt_coverage",
              "mean_np_probability_on_gt", "postprocessed_gt_coverage", "overlapping_pred_instances",
              "best_pred_id", "max_pred_iou"]
    with (output / "instance_diagnostics.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    saved = []
    sampled = [item for c in class_ids for item in examples[c]]
    for row, rgb, gt, probability, pred in sorted(sampled, key=lambda item: (item[0]["class_id"], item[0]["patch"], item[0]["gt_instance_id"])):
        identity = row["gt_instance_id"]
        class_id = row["class_id"]
        target_outline = boundary_overlay((gt == identity).astype(np.int32), [1])
        fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
        for ax in axes:
            ax.axis("off")
        axes[0].imshow(rgb)
        axes[1].imshow(rgb)
        axes[1].imshow(boundary_overlay(gt, [identity]))
        axes[2].imshow(probability >= 0.5, cmap="gray", vmin=0, vmax=1)
        axes[2].imshow(target_outline)
        axes[3].imshow(rgb)
        axes[3].imshow(boundary_overlay(pred))
        axes[3].imshow(target_outline)
        titles = ["Original", f"GT: selected class {class_id} in yellow",
                  f"Raw NP >= 0.5\nGT coverage: {row['np_gt_coverage']:.1%}",
                  f"Final predicted instances\nMax IoU: {row['max_pred_iou']:.3f}"]
        for ax, title in zip(axes, titles):
            ax.set_title(title, fontsize=10)
        fig.suptitle(f"Fold 3 | {row['tissue']} | Patch {row['patch']} | GT instance {identity} | Epoch {checkpoint['epoch']}")
        fig.text(0.5, 0.03, "Yellow = selected unmatched GT nucleus. Cyan = other GT / predicted boundaries. Coverage alone does not identify the cause.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.10, 1, 0.91))
        (output / f"class{class_id}").mkdir(exist_ok=True)
        filename = f"class{class_id}/{row['tissue']}_p{row['patch']:04d}_gt{identity}_miss.png"
        fig.savefig(output / filename, dpi=180)
        plt.close(fig)
        saved.append({**row, "figure": filename})
    class_summaries = [summarize_class(rows, c) for c in class_ids]
    with (output / "per_class_diagnosis.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(class_summaries[0]))
        writer.writeheader()
        writer.writerows(class_summaries)
    summary = {"checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"], "split": "test", "fold": 3,
               "classes": class_ids, "gt_instances": len(rows), "per_class": class_summaries,
               "sampling": "uniform random unmatched GT instances separately per selected class", "seed": args.seed,
               "examples_per_class": args.examples_per_class, "region": "central_164x164",
               "matching": "class-agnostic strict IoU > 0.5", "precision": "float32",
               "examples": saved, "note": "Post-hoc test error analysis only; no model or threshold changes. Coverage is not a causal diagnosis."}
    (output / "diagnostic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in class_summaries:
        print(f"Class {row['class_id']}: GT={row['gt_instances']} | unmatched={row['unmatched_instances']} | "
              f"zero raw NP coverage among unmatched={row['unmatched_with_zero_raw_np_coverage']} | "
              f"matched wrong type={row['matched_wrong_type']}")
    print(f"Figures: {len(saved)}")
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
