import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
import warnings
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pannuke_nuclear.data import PanNukeNuclearDataset
from pannuke_nuclear.augmentations import build_augmentation
from pannuke_nuclear.models import build_hovernet
from pannuke_nuclear.losses import configure_loss
from pannuke_nuclear.reproducibility import (
    seed_everything,
    seed_worker,
    make_generator,
)
from pannuke_nuclear.train import run_epoch
from pannuke_nuclear.validation import run_validation
from pannuke_nuclear.resume import recover_histories
from pannuke_nuclear.batch_diagnostics import CheckedLoader, diagnostic_epoch
from pannuke_nuclear.sampling import build_class_oversampling_sampler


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
        default=None,
    )
    parser.add_argument(
        "--dataset-root",
        default=None,
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--debug-batches", action="store_true", help="CPU target checks and synchronized batch logs; forces zero workers and unpinned memory.")
    parser.add_argument("--resume", type=Path, help="Continue an interrupted run from its last.pt; total epochs cannot change.")
    args = parser.parse_args()
    if args.debug_batches and os.environ.get("CUDA_LAUNCH_BLOCKING") != "1":
        parser.error("--debug-batches requires CUDA_LAUNCH_BLOCKING=1 before starting Python.")

    resume_checkpoint = None
    if args.resume:
        if args.config is not None or args.epochs is not None:
            parser.error("With --resume, use the saved configuration; omit --config and --epochs.")
        resume_path = args.resume.expanduser()
        if not resume_path.is_absolute():
            resume_path = PROJECT_ROOT / resume_path
        resume_checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        config = dict(resume_checkpoint["config"])
        if not 1 <= resume_checkpoint["epoch"] < config["num_epochs"]:
            raise ValueError("The saved run has no remaining epochs to resume.")
    else:
        config_path = Path(args.config or "configs/01_hovernet_baseline.json")
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        with config_path.open(encoding="utf-8") as file:
            config = json.load(file)
        if args.epochs is not None:
            config["num_epochs"] = args.epochs

    config.setdefault("ce_implementation", "official_probability")
    configure_loss(config["ce_implementation"], config.get("tp_class_weights"))
    print(f"Cross-entropy implementation: {config['ce_implementation']}")
    print(f"TP CE class weights: {config.get('tp_class_weights', 'uniform')}")

    supported = {
        "model": "hovernet",
        "model_mode": "fast",
        "optimizer": "adam",
        "freeze_encoder": False,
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

    scheduler_name = config.get("scheduler", "none")
    if scheduler_name not in ("none", "cosine"):
        raise ValueError("scheduler must be 'none' or 'cosine'.")
    if scheduler_name == "cosine":
        min_lr = float(config["min_learning_rate"])
        if not np.isfinite(min_lr) or not 0 <= min_lr <= config["learning_rate"]:
            raise ValueError("min_learning_rate must be finite and between 0 and learning_rate.")

    training_augmentation = build_augmentation(config.get("augmentation", "none"))

    sampling_config = config.get("sampling", {"strategy": "shuffle"})
    if not isinstance(sampling_config, dict):
        raise ValueError("sampling must be a JSON object.")
    sampling_strategy = sampling_config.get("strategy", "shuffle")
    if sampling_strategy not in ("shuffle", "class_oversampling"):
        raise ValueError(f"Unsupported sampling strategy: {sampling_strategy}")
    if sampling_strategy == "class_oversampling":
        class_id = sampling_config.get("class_id")
        if type(class_id) is not int or not 1 <= class_id <= 5:
            raise ValueError("sampling.class_id must be an integer from 1 to 5.")
        if "positive_weight" not in sampling_config:
            raise ValueError("sampling.positive_weight is required.")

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
    best_f1_path = checkpoint_dir / f"{run_name}_best_tp_f1.pt"
    confusion_path = metrics_dir / f"{run_name}_val_tp_confusion_by_epoch.csv"
    last_path = checkpoint_dir / f"{run_name}_last.pt"
    history_path = metrics_dir / f"{run_name}_epoch_metrics.csv"
    saved_config_path = metrics_dir / f"{run_name}_config.json"

    output_paths = (best_path, best_f1_path, confusion_path, last_path, history_path, saved_config_path)
    if resume_checkpoint is None:
        for path in output_paths:
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}\nUse a new experiment_id or a different epoch count.")
    else:
        if resume_path.resolve() != last_path.resolve() or resume_checkpoint["run_name"] != run_name:
            raise ValueError("Resume must use this run's original last.pt in outputs/checkpoints.")
        for path in output_paths:
            if not path.is_file():
                raise FileNotFoundError(f"Required resume file missing: {path}")
        resumed_history, resumed_confusion = recover_histories(resume_checkpoint, history_path, confusion_path)
        for path, epoch_key in ((best_path, "best_epoch"), (best_f1_path, "best_tp_f1_epoch")):
            best_saved = torch.load(path, map_location="cpu", weights_only=False)
            if best_saved["run_name"] != run_name or best_saved["epoch"] != resume_checkpoint[epoch_key]:
                raise ValueError(f"Best checkpoint is inconsistent with last checkpoint: {path}")
            del best_saved

    seed_everything(config["seed"])
    configure_known_warnings()

    if not torch.cuda.is_available():
        raise RuntimeError("This training setup requires CUDA.")

    device = torch.device("cuda")
    dataset_root = Path(args.dataset_root or config.get("dataset_root", Path.home() / "datasets/PanNuke")).expanduser().resolve()
    config["dataset_root"] = str(dataset_root)

    train_dataset = build_dataset(dataset_root, config["train_fold"])
    val_dataset = build_dataset(dataset_root, config["val_fold"])

    train_generator = make_generator(config["seed"])
    val_generator = make_generator(config["seed"] + 1)

    train_sampler = None
    sampling_summary = None
    if sampling_strategy == "class_oversampling":
        train_sampler, sampling_summary = build_class_oversampling_sampler(
            train_dataset,
            class_id=sampling_config["class_id"],
            positive_weight=float(sampling_config["positive_weight"]),
            seed=config["seed"],
            num_samples=len(train_dataset),
        )
        print(f"Sampling: class {sampling_config['class_id']}, "
              f"weight {sampling_config['positive_weight']}, replacement=True")
        print(f"Class-containing patches: {sampling_summary['patches_containing_class']} / "
              f"{sampling_summary['dataset_patches']}")
        print(f"Expected class-containing draws: "
              f"{sampling_summary['expected_class_patch_percent']:.2f}%")
        print(f"First-epoch preview: {sampling_summary['preview_class_patch_draws']} "
              f"class-containing draws / {sampling_summary['draws_per_epoch']}; "
              f"{sampling_summary['preview_unique_patches']} unique patches")

    # Sampling weights were calculated above from unaugmented TP targets.
    # Attach only to training, before DataLoader workers are started.
    train_dataset.augmentation = training_augmentation
    print("Training augmentation:", json.dumps(config.get("augmentation", "none")))

    loader_options = {
        "batch_size": config["batch_size"],
        "num_workers": 0 if args.debug_batches else config["num_workers"],
        "pin_memory": not args.debug_batches,
        "persistent_workers": not args.debug_batches and config["num_workers"] > 0,
        "worker_init_fn": initialize_worker,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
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
    if len(train_loader) == 0:
        raise ValueError("Training dataset must contain at least one full batch.")
    if args.debug_batches:
        debug_dir = PROJECT_ROOT / "outputs" / "diagnostics" / run_name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        train_loader = CheckedLoader(train_loader, debug_dir / "batches.jsonl", "train", device)
        val_loader = CheckedLoader(val_loader, debug_dir / "batches.jsonl", "val", device)
        train_loader.record("session_started", torch_version=str(torch.__version__),
                            cuda_version=torch.version.cuda, num_workers=0, pin_memory=False,
                            cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING"))
        print(f"Batch diagnostics: {debug_dir / 'batches.jsonl'}")
        print("Debug execution: workers=0, pin_memory=False, CUDA synchronization enabled.")

    pretrained_path = Path(config["pretrained_path"])
    if not pretrained_path.is_absolute():
        pretrained_path = PROJECT_ROOT / pretrained_path

    model = (build_hovernet() if resume_checkpoint is not None else
             build_hovernet(pretrained_path=pretrained_path)).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    scheduler = None
    if scheduler_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["num_epochs"],
            eta_min=min_lr,
        )
        print(f"LR scheduler: cosine | {config['learning_rate']:.2e} -> {min_lr:.2e} "
              f"over {config['num_epochs']} epochs (step after each epoch)")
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
    if sampling_summary is not None:
        saved_config["sampling_summary"] = sampling_summary
    if resume_checkpoint is None:
        with saved_config_path.open("x", encoding="utf-8") as file:
            json.dump(saved_config, file, indent=2)

    history = []
    best_val_loss = float("inf")
    best_epoch = None
    best_tp_f1 = -1.0
    best_tp_f1_epoch = None
    confusion_history = []
    start_epoch = 1
    resume_events = []
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
            if scheduler.T_max != config["num_epochs"] or scheduler.last_epoch != resume_checkpoint["epoch"]:
                raise ValueError("Saved cosine schedule does not match the epoch boundary.")
        if abs(optimizer.param_groups[0]["lr"] - resume_checkpoint["metrics"]["next_learning_rate"]) > 1e-12:
            raise ValueError("Saved optimizer LR does not match next_learning_rate.")
        history, confusion_history = resumed_history, resumed_confusion
        best_val_loss, best_epoch = resume_checkpoint["best_val_loss"], resume_checkpoint["best_epoch"]
        best_tp_f1, best_tp_f1_epoch = resume_checkpoint["best_tp_f1"], resume_checkpoint["best_tp_f1_epoch"]
        start_epoch = resume_checkpoint["epoch"] + 1
        saved_config = resume_checkpoint["config"]
        backup_dir = metrics_dir / f"{run_name}_resume_backups" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_dir.mkdir(parents=True, exist_ok=False)
        for path in output_paths:
            shutil.copy2(path, backup_dir / path.name)
        resume_events = list(resume_checkpoint.get("resume_events", []))
        resume_events.append({"resumed_at": datetime.now().astimezone().isoformat(),
                              "from_epoch": start_epoch - 1, "torch_version": str(torch.__version__),
                              "worker_rng_restored": False, "dataset_root": str(dataset_root)})
        resume_events[-1].update(debug_batches=args.debug_batches,
                                 effective_num_workers=loader_options["num_workers"],
                                 pin_memory=loader_options["pin_memory"])
        (backup_dir / "resume_event.json").write_text(json.dumps(resume_events[-1], indent=2), encoding="utf-8")
        # Restore after model creation and sampler scan, before creating loader iterators.
        rng = resume_checkpoint["rng_state"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        train_generator.set_state(rng["train_generator"])
        val_generator.set_state(rng["val_generator"])
        if train_sampler is not None:
            train_sampler.generator.set_state(rng["sampler_generator"])
        print(f"Resume: epoch {start_epoch}/{config['num_epochs']} | LR: {optimizer.param_groups[0]['lr']:.8g}")
        print(f"Backup: {backup_dir}")
        print("Worker RNG was not saved; augmentation sequence may differ from uninterrupted training.")
        del resume_checkpoint
    started_at = time.perf_counter()

    # The upper bar includes training, validation, and saving time.
    with tqdm(
        total=config["num_epochs"],
        initial=start_epoch - 1,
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
        for epoch in range(start_epoch, config["num_epochs"] + 1):
            epoch_start = time.perf_counter()
            # Record the LR used for training, before the end-of-epoch update.
            epoch_learning_rate = optimizer.param_groups[0]["lr"]

            train_call = (
                partial(diagnostic_epoch, run_epoch, train_loader, epoch, model, device)
                if args.debug_batches else
                partial(run_epoch, model, train_loader, device, epoch=epoch)
            )
            train_metrics = train_call(
                optimizer=optimizer,
                scaler=scaler,
                amp=config["amp"],
            )
            
            val_call = (
                partial(diagnostic_epoch, run_validation, val_loader, epoch, model, device)
                if args.debug_batches else
                partial(run_validation, model, val_loader, device, epoch=epoch)
            )
            val_metrics, val_cm = val_call(
                amp=config["amp"],
            )

            is_best = val_metrics["total_loss"] < best_val_loss
            is_best_tp_f1 = val_metrics["tp_macro_f1"] > best_tp_f1
            if is_best_tp_f1:
                best_tp_f1 = val_metrics["tp_macro_f1"]
                best_tp_f1_epoch = epoch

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
                "learning_rate": epoch_learning_rate,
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

            if train_sampler is not None:
                row.update(train_sampler.epoch_summary(
                    used_samples=len(train_loader) * config["batch_size"]
                ))

            for c in range(6):
                for metric in ("precision", "recall", "f1"):
                    row[f"val_tp_class{c}_{metric}"] = val_metrics[f"tp_class{c}_{metric}"]
                confusion_history.append({"epoch": epoch, "true_class": c,
                                          **{f"predicted_{p}": int(val_cm[c, p]) for p in range(6)}})
            row["is_best_tp_f1"] = is_best_tp_f1
            row["best_tp_f1_checkpoint"] = ""

            # Advance once per completed epoch; save optimizer and scheduler
            # at the same boundary, ready for the following epoch.
            if scheduler is not None:
                scheduler.step()
            row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
            row["is_best"] = is_best
            row["best_checkpoint"] = ""

            history.append(row)

            checkpoint = {
                "epoch": epoch,
                "run_name": run_name,
                "config": saved_config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "best_tp_f1": best_tp_f1,
                "best_tp_f1_epoch": best_tp_f1_epoch,
                "metrics": row.copy(),
                "epoch_history": history,
                "confusion_history": confusion_history,
                "resume_events": resume_events,
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all(),
                    "train_generator": train_generator.get_state(),
                    "val_generator": val_generator.get_state(),
                },
            }

            if train_sampler is not None:
                checkpoint["rng_state"]["sampler_generator"] = (
                    train_sampler.generator.get_state()
                )

            save_checkpoint(last_path, checkpoint)

            if is_best:
                save_checkpoint(best_path, checkpoint)
            if is_best_tp_f1:
                save_checkpoint(best_f1_path, checkpoint)

            write_history(history_path, history)
            write_history(confusion_path, confusion_history)
            overall.update(1)

    # Mark only the final best epoch after successful completion.
    history[best_epoch - 1]["best_checkpoint"] = (
        best_path.relative_to(PROJECT_ROOT).as_posix()
    )
    history[best_tp_f1_epoch - 1]["best_tp_f1_checkpoint"] = best_f1_path.relative_to(PROJECT_ROOT).as_posix()
    write_history(history_path, history)

    elapsed = timedelta(
        seconds=int(time.perf_counter() - started_at)
    )
    total_skipped = sum(row["skipped_updates"] for row in history)

    print("\nTraining completed")
    print(f"Run: {run_name}")
    print(f"Completed epochs: {config['num_epochs']}")
    print(f"{'This session time' if start_epoch > 1 else 'Total time'}: {elapsed}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Total skipped updates: {total_skipped}")
    print(f"Best checkpoint: {best_path}")
    print(f"Best TP macro F1: {best_tp_f1:.6f} | Epoch: {best_tp_f1_epoch}")
    print(f"Best TP F1 checkpoint: {best_f1_path}")
    print(f"Validation confusion CSV: {confusion_path}")
    print(f"Last checkpoint: {last_path}")
    print(f"History CSV: {history_path}")


if __name__ == "__main__":
    main()
