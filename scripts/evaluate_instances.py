"""NP/HV instance separation and foreground TP aggregation for validation/test.

Run in the existing PanNuke environment. Test access requires --split test.
Outputs are versioned by checkpoint epoch and evaluation protocol.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pannuke_nuclear.instance_postprocessing import postprocess, load_official_processor, TYPE_POLICY
from pannuke_nuclear.instance_metrics import evaluate_patch, mean_present, summarize


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_tissues(path, count):
    values = np.load(path, allow_pickle=False).reshape(-1)
    if len(values) != count:
        raise ValueError("Tissue names must align one-to-one with dataset patches")
    names = []
    for value in values:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if not isinstance(value, (str, np.str_)) or not value.strip():
            raise ValueError("Expected nonempty tissue names")
        names.append(str(value))
    return names


def preview(path, rgb, gt_np, np_probability, gt_inst, pred_inst, gt_type, pred_type, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from skimage.segmentation import find_boundaries
    # Raw NP threshold, before the official processor removes small regions.
    pred_np = np_probability >= 0.5
    instance_colors = np.vstack(([0.94, 0.94, 0.94, 1], plt.get_cmap("tab20")(np.arange(20))))
    type_colors = ["#eeeeee", "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
    fig, axes = plt.subplots(1, 7, figsize=(23, 4.5))
    axes[0].imshow(rgb)
    for ax, array in ((axes[1], gt_np), (axes[2], pred_np)):
        ax.imshow(array, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for ax, array in ((axes[3], gt_inst), (axes[4], pred_inst)):
        shown = np.where(array > 0, (array - 1) % 20 + 1, 0)
        ax.imshow(shown, cmap=ListedColormap(instance_colors), vmin=0, vmax=20, interpolation="nearest")
    for ax, array in ((axes[5], gt_type), (axes[6], pred_type)):
        ax.imshow(array, cmap=ListedColormap(type_colors), vmin=-0.5, vmax=5.5, interpolation="nearest")
    # Outline instance IDs, not class labels, so same-type neighbors remain visible.
    for instances, panel_indices in ((gt_inst, (3, 5)), (pred_inst, (4, 6))):
        boundary = find_boundaries(np.pad(instances, 1), mode="inner")[1:-1, 1:-1]
        outline = np.zeros((*instances.shape, 4), dtype=np.float32)
        outline[..., 3] = boundary
        for panel in panel_indices:
            axes[panel].imshow(outline, interpolation="nearest")
    for ax, name in zip(axes, ("Image: central crop", "GT NP mask", "Predicted NP mask (>= 0.5)", "GT instances", "Predicted instances", "GT types", "Predicted instance types")):
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.text(0.5, 0.025, "NP: white = nucleus. Black outlines: instance boundaries. Instance colors indicate IDs, not types or GT/prediction matches.",
             ha="center", fontsize=9)
    fig.legend(handles=[Patch(color=color, label="Background" if i == 0 else f"Class {i}")
                        for i, color in enumerate(type_colors)],
               loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=6,
               title="Type colors (last two panels)")
    fig.tight_layout(rect=(0, 0.20, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def preview_reservoir_slot(seen, capacity, rng):
    """Uniform sampling without replacement from eligible patches seen so far."""
    slot = seen - 1 if seen <= capacity else int(rng.integers(seen))
    return slot if slot < capacity else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--types", type=Path, help="Override tissue types.npy location")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-patches", type=int, help="Smoke test only; results explicitly marked partial")
    parser.add_argument("--amp", action="store_true", help="Optional AMP inference; use the same setting for both candidates")
    parser.add_argument("--output-dir", type=Path, help="New directory; existing directories are never overwritten")
    preview_options = parser.add_mutually_exclusive_group()
    preview_options.add_argument("--previews-per-tissue", type=int, help="Save up to this many random previews per tissue with at least one predicted instance; still evaluate the full split")
    preview_options.add_argument("--previews-per-class", type=int, help="Save up to this many random previews per GT class (1..5), requiring at least one predicted instance of any type; still evaluate the full split")
    parser.add_argument("--preview-seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0 or (args.max_patches is not None and args.max_patches < 1):
        parser.error("Batch size/max patches must be positive and workers nonnegative")
    preview_limit = args.previews_per_class if args.previews_per_class is not None else args.previews_per_tissue
    if preview_limit is not None:
        if preview_limit < 1:
            parser.error("Previews per group must be positive")
        if args.max_patches is not None:
            parser.error("Do not combine grouped previews with --max-patches")

    import torch
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything

    checkpoint_path = args.checkpoint.expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    # Load only your own trusted checkpoints (they include non-tensor RNG data).
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("model_mode") != "fast":
        raise ValueError("This central164 protocol requires HoVer-Net fast mode")
    fold = config[f"{args.split}_fold"]
    if len({config["train_fold"], config["val_fold"], config["test_fold"]}) != 3:
        raise ValueError("Training, validation, and test folds must differ")
    split_label = "validation" if args.split == "val" else "test"
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing CUDA training environment")
    seed_everything(config["seed"])
    root = (args.dataset_root or Path(config.get("dataset_root", str(Path.home() / "datasets/PanNuke")))).expanduser()
    image_dir = root / f"fold_{fold}/images/fold{fold}"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / f"fold_{fold}/masks/fold{fold}/masks.npy")
    types_path = (args.types or image_dir / "types.npy").expanduser()
    tissues = load_tissues(types_path, len(dataset))
    preview_rng = np.random.default_rng(args.preview_seed)
    preview_groups = [f"class{c}" for c in range(1, 6)] if args.previews_per_class is not None else sorted(set(tissues))
    preview_candidates = {group: [] for group in preview_groups}
    eligible_counts = dict.fromkeys(preview_candidates, 0)
    count = min(args.max_patches, len(dataset)) if args.max_patches else len(dataset)
    if count == 0:
        raise ValueError(f"Empty {split_label} set")
    partial = count != len(dataset)
    loader = DataLoader(Subset(dataset, range(count)), batch_size=args.batch_size,
                        num_workers=args.num_workers, shuffle=False, pin_memory=False)
    processor = load_official_processor()
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    official_file = ROOT / "third_party/hover_net/models/hovernet/post_proc.py"
    protocol = {"version": "central164_instance_v1", "region": "central_164x164",
                "border_instances": "retain truncated GT and predicted instances without splitting IDs",
                "typing": TYPE_POLICY, "instance_match": "strict IoU > 0.5",
                "aggregation": "class PQ mean within GT-present classes per patch, then patch mean per tissue, then tissue mean",
                "empty_GT_policy": "exclude empty-GT class/patch from PQ mean; FP still counted in instance F1/confusion",
                "class_PQ": "mean over GT-present patches for each class",
                "classification": "class-agnostic IoU matching; wrong types, missed and spurious instances count as errors",
                "macro_f1": "classes 1..5, zero_division=0",
                "precision": "amp_float16" if args.amp else "float32",
                "official_processor_sha256": hashlib.sha256(official_file.read_bytes()).hexdigest(),
                "postprocessing_wrapper_sha256": hashlib.sha256((ROOT / "src/pannuke_nuclear/instance_postprocessing.py").read_bytes()).hexdigest(),
                "metrics_code_sha256": hashlib.sha256((ROOT / "src/pannuke_nuclear/instance_metrics.py").read_bytes()).hexdigest(),
                "targets_code_sha256": hashlib.sha256((ROOT / "src/pannuke_nuclear/targets.py").read_bytes()).hexdigest(),
                "tissues_sha256": hashlib.sha256(types_path.read_bytes()).hexdigest(),
                "dataset_root": str(root.resolve()), "fold": fold}
    tag = f"{checkpoint_path.stem}_epoch{checkpoint['epoch']}_fold{fold}_instances_{'amp' if args.amp else 'fp32'}"
    if partial:
        tag += f"_preview{count}"
    output = args.output_dir or ROOT / "outputs/instance_evaluation" / tag
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"status": "running", "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
                "split": args.split, "partial": partial, "patches": count, "total_patches": len(dataset),
                "protocol": protocol, "torch_version": str(torch.__version__),
                "note": "Central-crop evaluation; not directly comparable with published full-patch PanNuke benchmarks"}
    if args.split == "val":
        manifest["total_validation_patches"] = len(dataset)
    else:
        manifest["selection_note"] = "Held-out evaluation of a model and settings selected on validation; not for model selection"
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    patch_rows, class_rows = [], []
    cm = np.zeros((6, 6), dtype=np.int64)
    offset, class4_previews, all_background_instances = 0, 0, 0
    fields = ["patch", "tissue", "instance_id", "type_id", "area", "centroid_x", "centroid_y", "touches_border",
              "all_pixel_types_background", "mean_background_probability", "mean_assigned_type_probability"]
    try:
        with (output / "predicted_instances.csv").open("x", newline="", encoding="utf-8") as handle, torch.inference_mode():
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for images, targets in tqdm(loader, desc=f"Instances | {split_label} | epoch {checkpoint['epoch']} | fold {fold}"):
                with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                    predictions = model(images.cuda())
                np_prob = predictions["np"].float().softmax(1)[:, 1].cpu().numpy()
                hv = predictions["hv"].float().permute(0, 2, 3, 1).cpu().numpy()
                tp_prob = predictions["tp"].float().softmax(1).permute(0, 2, 3, 1).cpu().numpy()
                for j in range(len(images)):
                    idx = offset + j
                    gt_inst = targets["instance"][j].numpy()
                    gt_type = targets["tp"][j].numpy()
                    if gt_inst.shape != (164, 164) or np_prob[j].shape != gt_inst.shape:
                        raise ValueError("This protocol requires aligned central 164x164 outputs/GT")
                    pred_inst, pred_type, objects = postprocess(np_prob[j], hv[j], tp_prob[j], processor)
                    binary, classes, matrix = evaluate_patch(gt_inst, gt_type, pred_inst, pred_type)
                    cm += matrix
                    patch_rows.append({"patch": idx, "tissue": tissues[idx], **binary,
                                       "mPQ": mean_present([r["pq"] for r in classes])})
                    class_rows.extend({"patch": idx, "tissue": tissues[idx], **r} for r in classes)
                    writer.writerows({"patch": idx, "tissue": tissues[idx], **r} for r in objects)
                    all_background_instances += sum(r["all_pixel_types_background"] for r in objects)
                    if preview_limit is not None:
                        if binary["pred_instances"] > 0:
                            groups = ([f"class{c}" for c in range(1, 6) if (gt_type == c).any()]
                                      if args.previews_per_class is not None else [tissues[idx]])
                            for group in groups:
                                eligible_counts[group] += 1
                                slot = preview_reservoir_slot(eligible_counts[group], preview_limit, preview_rng)
                                if slot is not None:
                                    rgb = images[j].permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
                                    # Copies avoid retaining complete inference batches in memory.
                                    candidate = (idx, rgb, targets["np"][j].numpy().copy(), np_prob[j].copy(),
                                                 gt_inst.copy(), pred_inst.copy(), gt_type.copy(), pred_type.copy())
                                    if slot == len(preview_candidates[group]):
                                        preview_candidates[group].append(candidate)
                                    else:
                                        preview_candidates[group][slot] = candidate
                        continue
                    has4 = bool((gt_type == 4).any())
                    save_preview = idx in (0, 81, 100) or (has4 and class4_previews < 3)
                    if save_preview:
                        if has4:
                            class4_previews += 1
                        rgb = images[j].permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
                        figure_path = output / f"patch{idx:04d}_instances.png"
                        maps_path = output / f"patch{idx:04d}_maps.npz"
                        preview(figure_path, rgb, targets["np"][j].numpy(), np_prob[j], gt_inst, pred_inst, gt_type, pred_type,
                                f"{checkpoint_path.stem}\nEpoch {checkpoint['epoch']} | Fold {fold} | {tissues[idx]} | Patch {idx}")
                        np.savez_compressed(maps_path, gt_instance=gt_inst, gt_type=gt_type,
                                            pred_instance=pred_inst, pred_type=pred_type)
                offset += len(images)
                handle.flush()
        metrics, tissue_rows, per_class = summarize(patch_rows, class_rows, cm)
        write_csv(output / "per_patch.csv", patch_rows)
        write_csv(output / "per_patch_class_pq.csv", class_rows)
        write_csv(output / "per_tissue.csv", tissue_rows)
        write_csv(output / "per_class.csv", per_class)
        write_csv(output / "instance_type_confusion.csv", [{"true_class_or_unmatched": i,
                  **{f"predicted_{k}_or_unmatched" if k == 0 else f"predicted_{k}": int(cm[i, k]) for k in range(6)}} for i in range(6)])
        if preview_limit is not None:
            samples, sampling_counts = [], []
            for group, candidates in preview_candidates.items():
                group_dir = output / group
                group_dir.mkdir(exist_ok=True)
                for idx, rgb, gt_np, prob, gt_inst, pred_inst, gt_type, pred_type in sorted(candidates, key=lambda item: item[0]):
                    tissue = tissues[idx]
                    filename = f"{tissue}_p{idx:04d}.png"
                    preview(group_dir / filename, rgb, gt_np, prob, gt_inst, pred_inst, gt_type, pred_type,
                            f"{checkpoint_path.stem}\nEpoch {checkpoint['epoch']} | Fold {fold} | {tissue} | Patch {idx}")
                    np.savez_compressed(group_dir / f"{tissue}_p{idx:04d}_maps.npz", gt_instance=gt_inst,
                                        gt_type=gt_type, pred_instance=pred_inst, pred_type=pred_type)
                    samples.append({"patch": idx, "tissue": tissue, "preview_seed": args.preview_seed,
                                    "figure": f"{group}/{filename}"})
                sampling_counts.append({"group": group, "eligible_patches": eligible_counts[group],
                                        "saved_previews": len(candidates)})
                print(f"{group}: saved {len(candidates)}/{preview_limit}; eligible patches: {eligible_counts[group]}")
            write_csv(output / "preview_samples.csv", samples, ["patch", "tissue", "preview_seed", "figure"])
            write_csv(output / "preview_sampling_counts.csv", sampling_counts)
            manifest["preview_sampling"] = {"policy": ("uniform per GT-present class among patches with pred_instances > 0; cross-class repeats allowed"
                                                       if args.previews_per_class is not None else "uniform per tissue among patches with pred_instances > 0"),
                                            "seed": args.preview_seed, "requested_per_group": preview_limit,
                                            "saved_previews": len(samples)}
        manifest.update(status="complete", metrics=metrics, all_pixel_background_instances=all_background_instances,
                        tissues=sorted(set(tissues[:count])))
        summary_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        print("\nPARTIAL SMOKE TEST — not for model selection" if partial else f"\nFull {split_label} completed")
        for key, value in metrics.items():
            print(f"{key}: {value:.6f}" if value is not None else f"{key}: N/A")
        print(f"Outputs: {output}")
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), completed_patches=len(patch_rows))
        summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
