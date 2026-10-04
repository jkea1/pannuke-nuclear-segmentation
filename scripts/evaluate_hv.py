"""Evaluate NP-independent H/V errors and export a README table for a full split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def error_sums(prediction, target, foreground):
    if prediction.shape != target.shape or prediction.shape != (2, *foreground.shape):
        raise ValueError("Expected aligned CHW H/V maps and HW foreground")
    delta = prediction.astype(np.float64) - target.astype(np.float64)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite HV prediction or target")
    squared = delta ** 2
    return {"pixels": int(foreground.size), "foreground_pixels": int(foreground.sum()),
            "squared_error_all": float(squared.sum()),
            "squared_error_foreground": float(squared[:, foreground].sum()),
            "absolute_error_h_foreground": float(np.abs(delta[0, foreground]).sum()),
            "absolute_error_v_foreground": float(np.abs(delta[1, foreground]).sum())}


def aggregate(rows):
    pixels = sum(r["pixels"] for r in rows)
    foreground = sum(r["foreground_pixels"] for r in rows)
    msge = [r["hv_msge"] for r in rows if r["hv_msge"] is not None]
    return {"patches": len(rows), "foreground_pixels": foreground,
            "hv_mse_all": sum(r["squared_error_all"] for r in rows) / (2 * pixels) if pixels else None,
            "hv_mse_foreground": sum(r["squared_error_foreground"] for r in rows) / (2 * foreground) if foreground else None,
            "h_mae_foreground": sum(r["absolute_error_h_foreground"] for r in rows) / foreground if foreground else None,
            "v_mae_foreground": sum(r["absolute_error_v_foreground"] for r in rows) / foreground if foreground else None,
            "hv_msge_gt_present_patch_mean": float(np.mean(msge)) if msge else None,
            "msge_included_patches": len(msge)}


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Batch size must be positive and workers nonnegative")

    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything
    # The same official function imported by the training loss module.
    from pannuke_nuclear.losses import msge_loss
    import inspect

    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config.get("model_mode") != "fast":
        raise ValueError("This script requires fast mode with central 164x164 targets")
    if len({config["train_fold"], config["val_fold"], config["test_fold"]}) != 3:
        raise ValueError("Training, validation and test folds must differ")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the existing CUDA environment")
    seed_everything(config["seed"])
    fold = config[f"{args.split}_fold"]
    root = (args.dataset_root or Path(config.get("dataset_root", str(Path.home() / "datasets/PanNuke")))).expanduser()
    image_dir = root / f"fold_{fold}/images/fold{fold}"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / f"fold_{fold}/masks/fold{fold}/masks.npy")
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    if len(tissues) != len(dataset) or len(dataset) == 0:
        raise ValueError("Empty dataset or inconsistent tissue labels")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=False)
    manifest = {"status": "running", "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"],
                "split": args.split, "fold": fold, "total_patches": len(dataset), "region": "central_164x164",
                "precision": "float32 inference, float64 MSE/MAE accumulation", "batch_size": args.batch_size,
                "foreground": "GT NP == 1; independent of predicted NP", "torch_version": str(torch.__version__),
                "msge_function": f"{msge_loss.__module__}.{msge_loss.__name__}",
                "msge_source_sha256": hashlib.sha256(Path(inspect.getfile(msge_loss)).read_bytes()).hexdigest(),
                "aggregation": {"mse_mae": "pooled pixel/channel errors, not tissue averages",
                                "msge": "official loss per patch, arithmetic mean over GT-foreground-present patches; excludes empty-GT patches"},
                "note": "MSGE uses the training loss function, but patch-wise averaging differs from a batch-averaged training loss. Test diagnostics are not for model selection."}
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    try:
        with torch.inference_mode():
            for images, targets in tqdm(loader, desc=f"HV evaluation | {args.split} Fold {fold}"):
                prediction = model(images.cuda())["hv"].float()
                truth = targets["hv"].cuda().float()
                focus = (targets["np"].cuda() == 1).float()
                if prediction.shape != truth.shape or tuple(prediction.shape[1:]) != (2, 164, 164):
                    raise ValueError("Expected aligned (B,2,164,164) H/V maps")
                pred_cpu = prediction.cpu().numpy()
                truth_cpu = truth.cpu().numpy()
                for j in range(len(images)):
                    idx = len(rows)
                    tissue = tissues[idx]
                    tissue = tissue.decode() if isinstance(tissue, bytes) else str(tissue)
                    foreground = targets["np"][j].numpy() == 1
                    sums = error_sums(pred_cpu[j], truth_cpu[j], foreground)
                    msge = None
                    if sums["foreground_pixels"]:
                        msge = float(msge_loss(truth[j:j+1].permute(0, 2, 3, 1).contiguous(),
                                               prediction[j:j+1].permute(0, 2, 3, 1).contiguous(),
                                               focus[j:j+1]).item())
                        if not np.isfinite(msge):
                            raise ValueError(f"Non-finite MSGE at patch {idx}")
                    rows.append({"patch": idx, "tissue": tissue, **sums, "hv_msge": msge})
        metrics = aggregate(rows)
        per_tissue = [{"tissue": tissue, **aggregate([r for r in rows if r["tissue"] == tissue])}
                      for tissue in sorted({r["tissue"] for r in rows})]
        write_csv(output / "per_patch_hv.csv", rows)
        write_csv(output / "per_tissue_hv.csv", per_tissue)
        write_csv(output / "overall_hv.csv", [metrics])
        definitions = [("HV MSE — all pixels", "hv_mse_all"),
                       ("HV MSE — GT nucleus pixels", "hv_mse_foreground"),
                       ("HV MSGE — GT-present patch mean", "hv_msge_gt_present_patch_mean"),
                       ("H MAE — GT nucleus pixels", "h_mae_foreground"),
                       ("V MAE — GT nucleus pixels", "v_mae_foreground")]
        lines = ["#### Quantitative HV Prediction Performance", "",
                 f"Checkpoint epoch {checkpoint['epoch']}; {args.split} Fold {fold}; all {len(rows):,} patches; central 164 × 164 region.", "",
                 f"| Metric | {args.split.capitalize()} result |", "|---|---:|"]
        for title, key in definitions:
            value = "N/A" if metrics[key] is None else f"{metrics[key]:.6f}"
            lines.append(f"| {title} | {value} |")
        lines += ["", "Lower values indicate better agreement with GT H/V targets. MSE and MAE pool pixel errors across the split.",
                  "Foreground is defined by GT NP, not predicted NP. MSE averages both H/V channels; MAE is reported separately.",
                  f"MSGE uses the official training loss function per patch, averaged over {metrics['msge_included_patches']:,} patches containing GT foreground.",
                  "Its aggregation differs from batch-averaged training loss. Empty-GT patches are excluded from MSGE, but remain in all-pixel MSE."]
        (output / "hv_results_readme.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest.update(status="complete", evaluated_patches=len(rows), metrics=metrics)
        summary_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        print("\n".join(lines))
        print(f"Outputs: {output}")
    except BaseException as error:
        manifest.update(status="failed", completed_patches=len(rows), error=repr(error))
        summary_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
