"""Compare completed full-validation instance evaluations with identical protocols."""
import argparse
import csv
import json
from pathlib import Path


def comparison_rows(paths):
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(d.get("split", "val") != "val" for d in documents):
        raise ValueError("Test results must not be used for validation model selection")
    if any(d["status"] != "complete" or d["partial"] for d in documents):
        raise ValueError("Use completed FULL validation evaluations, not smoke tests")
    first = documents[0]
    for other in documents[1:]:
        for key in ("protocol", "patches", "tissues", "torch_version"):
            if first[key] != other[key]:
                raise ValueError(f"Cannot compare different evaluation settings: {key}")
    rows = []
    for path, doc in zip(paths, documents):
        if doc["metrics"]["mPQ"] is None:
            raise ValueError("mPQ is undefined")
        rows.append({"checkpoint": doc["checkpoint"], "epoch": doc["epoch"],
                     **doc["metrics"], "summary": str(path.resolve())})
    return sorted(rows, key=lambda row: row["mPQ"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", nargs="+", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/instance_evaluation/comparison.csv"))
    args = parser.parse_args()
    if len(args.summaries) < 2:
        parser.error("Provide at least two summary.json files")
    rows = comparison_rows(args.summaries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Checkpoint | Epoch | mPQ | bPQ | Instance type macro F1")
    for row in rows:
        bpq = f"{row['bPQ']:.6f}" if row['bPQ'] is not None else "N/A"
        print(f"{Path(row['checkpoint']).name} | {row['epoch']} | {row['mPQ']:.6f} | {bpq} | {row['instance_type_macro_f1']:.6f}")
    print("Highest validation mPQ among these candidates:", rows[0]["checkpoint"])
    print("No test evaluation performed. Review per-class results before fixing the final model.")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
