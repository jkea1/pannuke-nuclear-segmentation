"""Rank saved instance previews by false-positive (unmatched prediction) count."""
import argparse
import csv
from pathlib import Path
from urllib.parse import quote


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def rank_previews(directory):
    metrics = {int(row["patch"]): row for row in read_csv(directory / "per_patch.csv")}
    rows = []
    for sample in read_csv(directory / "preview_samples.csv"):
        figure = sample["figure"]
        if not (directory / figure).is_file():
            continue
        patch = int(sample["patch"])
        metric = metrics[patch]
        row = {"patch": patch, "tissue": sample["tissue"]}
        row.update({key: int(metric[key]) for key in
                    ("gt_instances", "pred_instances", "tp", "fp", "fn")})
        row["fp_fraction"] = row["fp"] / row["pred_instances"] if row["pred_instances"] else 0.0
        row["figure"] = figure
        rows.append(row)
    return sorted(rows, key=lambda row: (-row["fp"], row["patch"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", required=True, type=Path)
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    directory = args.evaluation_dir.expanduser().resolve()
    csv_path = directory / "preview_fp_ranking.csv"
    md_path = directory / "preview_fp_review.md"
    for path in (csv_path, md_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    rows = rank_previews(directory)
    if not rows:
        raise ValueError("No existing preview images listed in preview_samples.csv")
    with csv_path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", *rows[0]])
        writer.writeheader()
        writer.writerows({"rank": rank, **row} for rank, row in enumerate(rows, 1))
    lines = ["# Saved previews ranked by false-positive count", "",
             "FP means an unmatched predicted instance under class-agnostic IoU > 0.5 matching.",
             "This does not establish annotation omissions; segmentation errors can also produce FP.", "",
             "| Rank | Tissue | Patch | GT | Predicted | TP | FP | FN | FP / predicted |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for rank, row in enumerate(rows[:args.top], 1):
        lines.append(f"| {rank} | {row['tissue']} | {row['patch']} | {row['gt_instances']} | "
                     f"{row['pred_instances']} | {row['tp']} | {row['fp']} | {row['fn']} | {row['fp_fraction']:.1%} |")
    for rank, row in enumerate(rows[:args.top], 1):
        lines.extend(["", f"## {rank}. {row['tissue']} — patch {row['patch']} — FP {row['fp']}", "",
                      f"![{row['tissue']} patch {row['patch']}](<{quote(row['figure'], safe='/')}>)"])
    with md_path.open("x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"Ranked {len(rows)} existing preview images across {len({r['tissue'] for r in rows})} tissues.")
    print("Tissue | Patch | FP | FN | FP / predicted")
    for row in rows[:args.top]:
        print(f"{row['tissue']} | {row['patch']} | {row['fp']} | {row['fn']} | {row['fp_fraction']:.1%}")
    print(f"All rankings: {csv_path}")
    print(f"Top {min(args.top, len(rows))} image review: {md_path}")


if __name__ == "__main__":
    main()
