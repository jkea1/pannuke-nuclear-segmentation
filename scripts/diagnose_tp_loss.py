"""Inspect TP Dice components and GT-class probabilities without training."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def probability_summary(values, epsilon=1e-7):
    """Describe probabilities on selected GT pixels; return null if absent."""
    values = np.asarray(values)
    if values.size == 0:
        return None
    return {
        "pixels": int(values.size),
        "min": float(values.min()), "mean": float(values.mean()),
        "median": float(np.median(values)), "max": float(values.max()),
        "below_ce_clamp_percent": float(100 * np.mean(values < epsilon)),
        "exactly_zero_percent": float(100 * np.mean(values == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--class-id", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything, seed_worker, make_generator

    path = args.checkpoint.expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    # Our own trusted checkpoint includes non-tensor RNG metadata.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    fold = config[f"{args.split}_fold"]
    if fold == config.get("test_fold", 3):
        raise ValueError("The test fold is excluded from this diagnostic.")
    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA training environment for this diagnostic.")
    output = PROJECT_ROOT / "outputs/metrics" / (
        f"{path.stem}_fold{fold}_class{args.class_id}_tp_loss_diagnostics.json"
    )
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Already exists: {output}. Use --overwrite to replace it.")
    seed_everything(config["seed"])
    root = Path(args.dataset_root or config.get("dataset_root", Path.home() / "datasets/PanNuke")).expanduser()
    dataset = PanNukeNuclearDataset(
        image_path=root / f"fold_{fold}/images/fold{fold}/images.npy",
        mask_path=root / f"fold_{fold}/masks/fold{fold}/masks.npy",
    )
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False,
                        drop_last=False, num_workers=args.num_workers,
                        pin_memory=True, worker_init_fn=seed_worker,
                        generator=make_generator(config["seed"] + 1))
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    smooth, epsilon = 1e-3, 1e-7
    batch_records, selected_probabilities, selected_ce_probabilities = [], [], []
    weights, dice_rows, presence_rows = [], [], []
    selected_predictions = np.zeros(6, dtype=np.int64)
    offset = 0
    with torch.inference_mode():
        for images, targets in tqdm(loader, desc=f"Diagnose TP: {args.split}", unit="batch"):
            with torch.autocast("cuda", dtype=torch.float16, enabled=config.get("amp", False)):
                logits = model(images.cuda(non_blocking=True))["tp"]
            # Match losses.py: FP32 softmax with NHWC layout.
            probabilities = F.softmax(logits.float().permute(0, 2, 3, 1).contiguous(), dim=-1)
            if not torch.isfinite(probabilities).all().item():
                raise RuntimeError("Non-finite probabilities.")
            true_ids = targets["tp"].cuda(non_blocking=True)
            true = F.one_hot(true_ids.long(), num_classes=6).float()
            intersection = (probabilities * true).sum((0, 1, 2))
            pred_mass = probabilities.sum((0, 1, 2))
            gt_mass = true.sum((0, 1, 2))
            dice = 1 - (2 * intersection + smooth) / (pred_mass + gt_mass + smooth)
            dice_array = dice.cpu().numpy()
            presence = (gt_mass > 0).cpu().numpy()
            dice_rows.append(dice_array)
            presence_rows.append(presence)
            weights.append(len(images))
            selected = true_ids == args.class_id
            selected_probabilities.append(probabilities[..., args.class_id][selected].cpu().numpy())
            # xentropy_loss normalizes a second time before applying its clamp.
            ce_probabilities = probabilities / probabilities.sum(-1, keepdim=True)
            selected_ce_probabilities.append(ce_probabilities[..., args.class_id][selected].cpu().numpy())
            pred_ids = probabilities.argmax(-1)[selected].cpu().numpy()
            selected_predictions += np.bincount(pred_ids, minlength=6)
            batch_records.append({
                "first_patch_index": offset, "patch_count": len(images),
                "gt_pixels_per_class": gt_mass.long().cpu().tolist(),
                "predicted_probability_mass_per_class": pred_mass.cpu().tolist(),
                "dice_loss_per_class": dice_array.tolist(),
            })
            offset += len(images)

    dice_rows = np.asarray(dice_rows)
    presence_rows = np.asarray(presence_rows)
    weights = np.asarray(weights)
    per_class = []
    for c in range(6):
        present = presence_rows[:, c]
        row = {"class_id": c,
               "mean_dice_loss": float(np.average(dice_rows[:, c], weights=weights))}
        for label, mask in (("present", present), ("absent", ~present)):
            row[f"{label}_batches"] = int(mask.sum())
            row[f"mean_dice_loss_when_{label}"] = (
                float(np.average(dice_rows[mask, c], weights=weights[mask])) if mask.any() else None
            )
        per_class.append(row)
    raw_stats = probability_summary(np.concatenate(selected_probabilities), epsilon)
    ce_stats = probability_summary(np.concatenate(selected_ce_probabilities), epsilon)
    summary = {
        "checkpoint": str(path), "epoch": checkpoint["epoch"], "split": args.split,
        "fold": fold, "class_id": args.class_id, "samples": offset,
        "batch_size": config["batch_size"], "amp": config.get("amp", False),
        "dice_smooth": smooth, "ce_clamp_epsilon": epsilon,
        "evaluation": "eval mode; original patches once in index order; no oversampling",
        "aggregation": "Per-batch Dice components averaged with patch-count weights",
        "per_class_dice": per_class,
        "selected_gt_class_softmax_probabilities": raw_stats,
        "selected_gt_class_pre_clamp_ce_probabilities": ce_stats,
        "selected_gt_class_prediction_counts": selected_predictions.tolist(),
        "batches": batch_records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSplit: {args.split} | Fold: {fold} | Epoch: {checkpoint['epoch']}")
    print("Class | Dice loss | Present batches / loss | Absent batches / loss")
    def fmt(value):
        return "N/A" if value is None else f"{value:.6f}"
    for row in per_class:
        print(f"{row['class_id']:5d} | {row['mean_dice_loss']:.6f} | "
              f"{row['present_batches']} / {fmt(row['mean_dice_loss_when_present'])} | "
              f"{row['absent_batches']} / {fmt(row['mean_dice_loss_when_absent'])}")
    print(f"\nClass {args.class_id} probability on its GT pixels:")
    if raw_stats is None:
        print("No selected GT pixels; probability statistics are N/A.")
    else:
        print(f"GT pixels: {raw_stats['pixels']:,}")
        for key in ("min", "mean", "median", "max"):
            print(f"{key}: {raw_stats[key]:.6e}")
        print(f"CE input below {epsilon:g}: {ce_stats['below_ce_clamp_percent']:.2f}%")
        print(f"Softmax exactly zero: {raw_stats['exactly_zero_percent']:.2f}%")
    print(f"Prediction counts (classes 0-5): {selected_predictions.tolist()}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
