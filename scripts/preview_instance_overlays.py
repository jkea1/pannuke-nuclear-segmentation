"""Visualize selected test patches; highlight unmatched predictions, not confirmed GT omissions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def boundary_overlay(instances, yellow_ids=()):
    from skimage.segmentation import find_boundaries
    boundaries = find_boundaries(np.pad(instances, 1), mode="inner")[1:-1, 1:-1]
    overlay = np.zeros((*instances.shape, 4), dtype=np.float32)
    overlay[boundaries] = (0, 1, 1, 1)
    overlay[boundaries & np.isin(instances, list(yellow_ids))] = (1, 1, 0, 1)
    return overlay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--patches", nargs="+", type=int, default=[100, 238])
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from pannuke_nuclear.data import PanNukeNuclearDataset
    from pannuke_nuclear.models import build_hovernet
    from pannuke_nuclear.reproducibility import seed_everything
    from pannuke_nuclear.instance_postprocessing import postprocess, load_official_processor
    from pannuke_nuclear.instance_metrics import match_instances

    checkpoint_path = args.checkpoint.expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if config["test_fold"] != 3 or config.get("model_mode") != "fast":
        raise ValueError("This figure requires the Fold 3 test split and HoVer-Net fast mode")
    if len({config["train_fold"], config["val_fold"], config["test_fold"]}) != 3:
        raise ValueError("Training, validation and test folds must differ")
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the existing CUDA training environment")
    seed_everything(config["seed"])
    root = (args.dataset_root or Path(config.get("dataset_root", str(Path.home() / "datasets/PanNuke")))).expanduser()
    image_dir = root / "fold_3/images/fold3"
    dataset = PanNukeNuclearDataset(image_dir / "images.npy", root / "fold_3/masks/fold3/masks.npy")
    tissues = np.load(image_dir / "types.npy", allow_pickle=False).reshape(-1)
    patches = list(dict.fromkeys(args.patches))
    if len(tissues) != len(dataset) or any(i < 0 or i >= len(dataset) for i in patches):
        raise ValueError("Invalid patch index or misaligned tissue labels")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    model = build_hovernet()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    processor = load_official_processor()
    records = []
    with torch.inference_mode():
        for idx in patches:
            image, targets = dataset[idx]
            predictions = model(image.unsqueeze(0).cuda())
            np_prob = predictions["np"].float().softmax(1)[0, 1].cpu().numpy()
            hv = predictions["hv"].float()[0].permute(1, 2, 0).cpu().numpy()
            tp_prob = predictions["tp"].float().softmax(1)[0].permute(1, 2, 0).cpu().numpy()
            pred_inst, _, _ = postprocess(np_prob, hv, tp_prob, processor)
            gt_inst = targets["instance"].numpy()
            if gt_inst.shape != (164, 164) or pred_inst.shape != gt_inst.shape:
                raise ValueError("Expected aligned central 164x164 instance maps")
            pairs, gt_ids, pred_ids = match_instances(gt_inst, pred_inst)
            unmatched = sorted(set(pred_ids) - {p for _, p, _ in pairs})
            rgb = image.permute(1, 2, 0).numpy()[46:210, 46:210].clip(0, 255).astype(np.uint8)
            tissue = tissues[idx]
            tissue = tissue.decode("utf-8") if isinstance(tissue, bytes) else str(tissue)
            fig, axes = plt.subplots(1, 3, figsize=(12, 5))
            for ax in axes:
                ax.imshow(rgb, interpolation="nearest")
                ax.axis("off")
            axes[1].imshow(boundary_overlay(gt_inst), interpolation="nearest")
            axes[2].imshow(boundary_overlay(pred_inst, unmatched), interpolation="nearest")
            axes[0].set_title(f"Original: central crop\nFold 3 | {tissue} | Patch {idx}")
            axes[1].set_title(f"GT instances: {len(gt_ids)}")
            axes[2].set_title(f"Predicted instances: {len(pred_ids)} | FP: {len(unmatched)}")
            records.append({"patch": idx, "tissue": tissue, "gt_instances": len(gt_ids),
                            "pred_instances": len(pred_ids), "tp": len(pairs), "fp": len(unmatched),
                            "fn": len(gt_ids) - len(pairs), "unmatched_prediction_ids": unmatched})
            fig.suptitle(f"Exp checkpoint epoch {checkpoint['epoch']} | Test Fold 3 | Instance overlays")
            fig.legend(handles=[Line2D([0], [0], color="cyan", label="GT / matched prediction boundary"),
                                Line2D([0], [0], color="yellow", label="Unmatched prediction boundary (FP)")],
                       loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=2)
            fig.text(0.5, 0.02, "Class-agnostic IoU > 0.5 matching. Yellow regions are not confirmed annotation omissions.",
                     ha="center", fontsize=9)
            fig.tight_layout(rect=(0, 0.14, 1, 0.95))
            filename = f"fold3_p{idx:04d}_overlays.png"
            fig.savefig(output / filename, dpi=200)
            plt.close(fig)
            print(f"Saved: {output / filename}")
    (output / "overlay_details.json").write_text(json.dumps({
        "checkpoint": str(checkpoint_path), "epoch": checkpoint["epoch"], "fold": 3,
        "region": "central_164x164", "precision": "float32",
        "matching": "class-agnostic strict IoU > 0.5", "patches": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
