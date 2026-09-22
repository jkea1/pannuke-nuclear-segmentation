import argparse
import csv
import json
import random
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pannuke_nuclear.data import PanNukeNuclearDataset
from pannuke_nuclear.models import build_hovernet
from pannuke_nuclear.reproducibility import (
    seed_everything,
    seed_worker,
    make_generator,
)
from pannuke_nuclear.train import run_epoch


def configure_known_warnings():
    """Suppress only the two understood third-party warnings."""
    warnings.filterwarnings(
        "ignore",
        message=r"torch\.meshgrid: in an upcoming release.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"Only one label was provided to `remove_small_objects`.*",
        category=UserWarning,
    )


def initialize_worker(worker_id):
    seed_worker(worker_id)
    configure_known_warnings()


def make_run_name(config):
    mantissa, exponent = f"{config['learning_rate']:.8e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    lr_text = f"{mantissa}e{int(exponent)}"

    return (
        f"{config['experiment_id']}_{config['model']}_"
        f"{config['variant']}_{config['num_epochs']}ep_"
        f"lr{lr_text}_bs{config['batch_size']}_seed{config['seed']}"
    )


def build_dataset(dataset_root, fold):
    return PanNukeNuclearDataset(
        image_path=(
            dataset_root / f"fold_{fold}" / "images"
            / f"fold{fold}" / "images.npy"
        ),
        mask_path=(
            dataset_root / f"fold_{fold}" / "masks"
            / f"fold{fold}" / "masks.npy"
        ),
    )


def save_checkpoint(path, checkpoint):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def write_history(path, rows):
    """Rewrite the small history table atomically."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/01_hovernet_baseline.json",
    )
    parser.add_argument(
        "--dataset-root",
        default=str(Path.home() / "datasets" / "PanNuke"),
    )
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    if args.epochs is not None:
        config["num_epochs"] = args.epochs

    supported = {
        "model": "hovernet",
        "model_mode": "fast",
        "optimizer": "adam",
        "scheduler": "none",
        "freeze_encoder": False,
        "augmentation": "none",
        "deterministic": True,
        "checkpoint_metric": "val_total_loss",
    }
    for key, expected in supported.items():
        if config[key] != expected:
            raise ValueError(
                f"This script currently requires {key}={expected!r}."
            )

    if config["num_epochs"] < 1:
        raise ValueError("num_epochs must be positive.")

    folds = [
        config[key]
        for key in ("train_fold", "val_fold", "test_fold")
    ]
    if len(set(folds)) != 3:
        raise ValueError("Train, validation, and test folds must differ.")

    run_name = make_run_name(config)
    checkpoint_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    metrics_dir = PROJECT_ROOT / "outputs" / "metrics"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / f"{run_name}_best.pt"
    last_path = checkpoint_dir / f"{run_name}_last.pt"
    history_path = metrics_dir / f"{run_name}_epoch_metrics.csv"
    saved_config_path = metrics_dir / f"{run_name}_config.json"

    for path in (best_path, last_path, history_path, saved_config_path):
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}\n"
                "Use a new experiment_id or a different epoch count."
            )

    seed_everything(config["seed"])
    configure_known_warnings()

    if not torch.cuda.is_available():
        raise RuntimeError("This training setup requires CUDA.")

    device = torch.device("cuda")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    config["dataset_root"] = str(dataset_root)

    train_dataset = build_dataset(dataset_root, config["train_fold"])
    val_dataset = build_dataset(dataset_root, config["val_fold"])

    train_generator = make_generator(config["seed"])
    val_generator = make_generator(config["seed"] + 1)

    loader_options = {
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": True,
        "persistent_workers": config["num_workers"] > 0,
        "worker_init_fn": initialize_worker,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=train_generator,
        **loader_options,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        drop_last=False,
        generator=val_generator,
        **loader_options,
    )

    pretrained_path = Path(config["pretrained_path"])
    if not pretrained_path.is_absolute():
        pretrained_path = PROJECT_ROOT / pretrained_path

    model = build_hovernet(pretrained_path=pretrained_path).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=config["amp"],
        init_scale=config["amp_init_scale"],
    )

    saved_config = {
        **config,
        "run_name": run_name,
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "validation_region": "central_164x164",
        "tp_macro_f1_classes": [1, 2, 3, 4, 5],
        "tp_macro_f1_zero_division": 0,
    }
    with saved_config_path.open("x", encoding="utf-8") as file:
        json.dump(saved_config, file, indent=2)

    history = []
    best_val_loss = float("inf")
    best_epoch = None
    started_at = time.perf_counter()

    # The upper bar includes training, validation, and saving time.
    with tqdm(
        total=config["num_epochs"],
        desc="Overall",
        unit="epoch",
        position=0,
        leave=False,
        dynamic_ncols=True,
        smoothing=0,
        bar_format=(
            "{desc}: {percentage:3.0f}%|{bar}| "
            "{n_fmt}/{total_fmt} epochs "
            "[elapsed={elapsed}, remaining={remaining}]"
        ),
    ) as overall:
        for epoch in range(1, config["num_epochs"] + 1):
            epoch_start = time.perf_counter()

            train_metrics = run_epoch(
                model,
                train_loader,
                device,
                optimizer=optimizer,
                scaler=scaler,
                amp=config["amp"],
                epoch=epoch,
            )
            
            val_metrics = run_epoch(
                model,
                val_loader,
                device,
                amp=config["amp"],
                epoch=epoch,
            )

            is_best = val_metrics["total_loss"] < best_val_loss

            if is_best:
                best_val_loss = val_metrics["total_loss"]
                best_epoch = epoch

            row = {
                "timestamp": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
                "epoch": epoch,
                "train_loss": train_metrics["total_loss"],
                "val_loss": val_metrics["total_loss"],
                "val_np_dice": val_metrics["np_dice_score"],
                "val_tp_pixel_accuracy": val_metrics["tp_pixel_accuracy"],
                "val_tp_macro_f1": val_metrics["tp_macro_f1"],
                "skipped_updates": train_metrics["skipped_updates"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "amp_scale": scaler.get_scale(),
                "train_val_seconds": time.perf_counter() - epoch_start,
            }

            for name in (
                "np_ce_loss", "np_dice_loss",
                "tp_ce_loss", "tp_dice_loss",
                "hv_mse_loss", "hv_msge_loss",
            ):
                row[f"train_{name}"] = train_metrics[name]
                row[f"val_{name}"] = val_metrics[name]

            row["is_best"] = is_best
            row["best_checkpoint"] = ""

            history.append(row)

            checkpoint = {
                "epoch": epoch,
                "run_name": run_name,
                "config": saved_config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "metrics": row.copy(),
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all(),
                    "train_generator": train_generator.get_state(),
                    "val_generator": val_generator.get_state(),
                },
            }

            save_checkpoint(last_path, checkpoint)

            if is_best:
                save_checkpoint(best_path, checkpoint)

            write_history(history_path, history)
            overall.update(1)

    # Mark only the final best epoch after successful completion.
    history[best_epoch - 1]["best_checkpoint"] = (
        best_path.relative_to(PROJECT_ROOT).as_posix()
    )
    write_history(history_path, history)

    elapsed = timedelta(
        seconds=int(time.perf_counter() - started_at)
    )
    total_skipped = sum(row["skipped_updates"] for row in history)

    print("\nTraining completed")
    print(f"Run: {run_name}")
    print(f"Completed epochs: {config['num_epochs']}")
    print(f"Total time: {elapsed}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Total skipped updates: {total_skipped}")
    print(f"Best checkpoint: {best_path}")
    print(f"Last checkpoint: {last_path}")
    print(f"History CSV: {history_path}")


if __name__ == "__main__":
    main()