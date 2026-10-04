"""Epoch-boundary resume validation and history recovery (no worker RNG recovery)."""
import csv
import json
from pathlib import Path


def read_history(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if value is None:
                raise ValueError(f"Malformed CSV: {path}")
            if key in ("timestamp", "best_checkpoint", "best_tp_f1_checkpoint"):
                continue
            try:
                row[key] = json.loads(value)
            except (ValueError, TypeError):
                if value in ("True", "False"):
                    row[key] = value == "True"
                else:
                    raise ValueError(f"Invalid value in {path}: {key}={value!r}")
    return rows


def recover_histories(checkpoint, history_path, confusion_path):
    epoch = checkpoint["epoch"]
    history = checkpoint.get("epoch_history")
    if history is None:
        history = read_history(history_path)
    confusion = checkpoint.get("confusion_history")
    if confusion is None:
        confusion = read_history(confusion_path)
    if [r["epoch"] for r in history] != list(range(1, epoch + 1)):
        raise ValueError("History must end exactly at the saved epoch; refusing to overwrite inconsistent history.")
    if [(r["epoch"], r["true_class"]) for r in confusion] != [
            (e, c) for e in range(1, epoch + 1) for c in range(6)]:
        raise ValueError("Confusion history is incomplete or ahead of checkpoint.")
    for key in ("val_loss", "val_tp_macro_f1", "next_learning_rate"):
        if abs(history[-1][key] - checkpoint["metrics"][key]) > 1e-10:
            raise ValueError(f"Checkpoint/history mismatch: {key}")
    for row in history:
        row["best_checkpoint"] = ""
        row["best_tp_f1_checkpoint"] = ""
    return history, confusion
