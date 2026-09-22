import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pannuke_nuclear.data import PanNukeNuclearDataset
from pannuke_nuclear.models import build_hovernet
from pannuke_nuclear.losses import compute_hovernet_loss
from pannuke_nuclear.reproducibility import (
    seed_everything,
    seed_worker,
    make_generator,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    seed_everything(42)

    pannuke_dir = Path.home() / "datasets" / "PanNuke"

    dataset = PanNukeNuclearDataset(
        image_path=pannuke_dir / "fold_1/images/fold1/images.npy",
        mask_path=pannuke_dir / "fold_1/masks/fold1/masks.npy",
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=make_generator(42),
    )

    model = build_hovernet(
        pretrained_path=(
            PROJECT_ROOT
            / "pretrained"
            / "ImageNet-ResNet50-Preact_pytorch.tar"
        )
    ).cuda()

    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=args.amp,
        init_scale=64.0,
    )

    skipped_updates = 0
    measured_skipped_updates = 0

    # Warm up before measuring steady-state training speed.
    warmup_steps = 5
    measured_steps = 15

    if len(loader) < warmup_steps + measured_steps:
        raise ValueError("Not enough batches for this benchmark.")

    iterator = iter(loader)
    elapsed_seconds = 0.0
    data_wait_seconds = 0.0

    for step in range(warmup_steps + measured_steps):
        if step == warmup_steps:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()
        step_start = time.perf_counter()

        # Include real data loading and target generation.
        images, targets = next(iterator)
        data_ready = time.perf_counter()

        images = images.cuda(non_blocking=True)
        targets = {
            name: value.cuda(non_blocking=True)
            for name, value in targets.items()
            if name in ("np", "tp", "hv")
        }

        optimizer.zero_grad(set_to_none=True)

        # Use mixed precision for the model's forward pass.
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=args.amp,
        ):
            predictions = model(images)

        # Compute official losses in float32 outside autocast.
        # compute_hovernet_loss already converts predictions to float32.
        loss, loss_terms = compute_hovernet_loss(predictions, targets)

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at step {step + 1}.")

        scale_before = scaler.get_scale()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # A reduced scale indicates an update skipped due to overflow.
        if args.amp and scaler.get_scale() < scale_before:
            skipped_updates += 1
            if step >= warmup_steps:
                measured_skipped_updates += 1

        torch.cuda.synchronize()
        step_end = time.perf_counter()

        if step >= warmup_steps:
            elapsed_seconds += step_end - step_start
            data_wait_seconds += data_ready - step_start

        del predictions, loss, loss_terms

    sample_count = measured_steps * args.batch_size
    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    print("\nBenchmark results")
    print(f"Batch size: {args.batch_size}")
    print(f"Workers: {args.num_workers}")
    print(f"Images/second: {sample_count / elapsed_seconds:.2f}")
    print(f"Seconds/step: {elapsed_seconds / measured_steps:.3f}")
    print(f"Data wait/step: {data_wait_seconds / measured_steps:.3f} s")
    print(f"Peak allocated GPU memory: {peak_gib:.2f} GiB")
    print(f"AMP enabled: {args.amp}")
    print(f"Skipped updates, including warmup: {skipped_updates}")
    print(f"Skipped updates during measurement: {measured_skipped_updates}")


if __name__ == "__main__":
    main()