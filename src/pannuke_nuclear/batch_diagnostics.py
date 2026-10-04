"""Opt-in CPU batch checks and durable progress logs for crash diagnosis."""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np


def check_arrays(images, targets):
    """Check the actual augmented targets; never repair or clamp labels."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"images must be Bx3xHxW, got {images.shape}")
    if not np.isfinite(images).all():
        raise ValueError("images contain NaN or infinity")
    batch = images.shape[0]
    summaries = {}
    for name, classes in (("np", 2), ("tp", 6)):
        labels = targets[name]
        if labels.ndim != 3 or labels.shape[0] != batch or labels.size == 0:
            raise ValueError(f"{name}: invalid target shape {labels.shape}")
        if not np.issubdtype(labels.dtype, np.integer):
            raise ValueError(f"{name}: labels must be integers, got {labels.dtype}")
        bad = (labels < 0) | (labels >= classes)
        if bad.any():
            location = tuple(int(x) for x in np.argwhere(bad)[0])
            raise ValueError(f"{name}: label {labels[location]} at batch/y/x={location}; expected 0..{classes-1}")
        summaries[name] = {"shape": list(labels.shape), "min": int(labels.min()), "max": int(labels.max())}
    if targets["np"].shape != targets["tp"].shape:
        raise ValueError("NP and TP spatial shapes differ")
    height, width = targets["np"].shape[1:]
    if height > images.shape[2] or width > images.shape[3]:
        raise ValueError("Targets are larger than the input image")
    hv = targets["hv"]
    if hv.shape != (batch, 2, height, width):
        raise ValueError(f"HV shape mismatch: {hv.shape}")
    if not np.isfinite(hv).all():
        raise ValueError("HV targets contain NaN or infinity")
    return summaries


class CheckedLoader:
    """Log before loading and before GPU work; sync at batch boundaries.

    Batch numbers are draw-order positions, not dataset sample IDs.
    CUDA_LAUNCH_BLOCKING=1 supplies operation-level traceback localization.
    """
    def __init__(self, loader, path, split, device):
        self.loader, self.path, self.split, self.device = loader, Path(path), split, device
        self.epoch = None
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def record(self, event, **values):
        row = {"time": datetime.now().astimezone().isoformat(), "split": self.split,
               "epoch": self.epoch, "event": event, **values}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def __iter__(self):
        import torch
        self.record("iterator_start")
        iterator = iter(self.loader)
        for number in range(1, len(self.loader) + 1):
            self.record("loading", batch=number)
            try:
                images, targets = next(iterator)
                arrays = {}
                for key in ("np", "tp", "hv"):
                    if targets[key].device.type != "cpu":
                        raise ValueError(f"{key} must be on CPU before validation")
                    arrays[key] = targets[key].detach().numpy()
                if images.device.type != "cpu":
                    raise ValueError("Images must be on CPU before validation")
                summary = check_arrays(images.detach().numpy(), arrays)
            except Exception as error:
                self.record("cpu_check_failed", batch=number, error=repr(error))
                raise
            self.record("cpu_checks_passed_gpu_pending", batch=number, targets=summary)
            yield images, targets
            # Includes forward, loss, backward and optimizer work by the consumer.
            torch.cuda.synchronize(self.device)
            self.record("batch_completed", batch=number)


def diagnostic_epoch(function, loader, epoch, model, device, **kwargs):
    loader.epoch = epoch
    loader.record("epoch_started")
    try:
        result = function(model, loader, device, epoch=epoch, **kwargs)
    except BaseException as error:
        loader.record("epoch_failed", error=repr(error))
        raise
    loader.record("epoch_completed")
    return result
