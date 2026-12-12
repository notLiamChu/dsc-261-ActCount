"""Summarize frozen VLM counting errors from merged predictions."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def count(value: str) -> int | None:
    return int(value) if value != "" else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    args = parser.parse_args()
    with args.csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No predictions")

    by_class: dict[str, list[dict]] = defaultdict(list)
    by_target: dict[int, list[dict]] = defaultdict(list)
    errors = []
    categories = defaultdict(int)
    for row in rows:
        row["count"] = count(row["count"])
        row["target"] = count(row["target"])
        row["human_heatmap_count"] = count(row["human_heatmap_count"])
        row["final_count"] = count(row["final_count"])
        row["heatmap_match"] = row["count"] == row["human_heatmap_count"]
        row["final_certain"] = row["final_status"] != "uncertain" and row["final_count"] is not None
        row["final_match"] = row["final_certain"] and row["count"] == row["final_count"]
        by_class[row["class"]].append(row)
        by_target[row["target"]].append(row)
        if row["final_certain"]:
            human_matches = row["human_heatmap_count"] == row["final_count"]
            category = ("human correct" if human_matches else "human wrong") + ", " + (
                "VLM correct" if row["final_match"] else "VLM wrong"
            )
            categories[category] += 1
        if not row["heatmap_match"] or (row["final_certain"] and not row["final_match"]):
            errors.append(row)

    def summarize(label: str, group: list[dict]) -> None:
        final = [row for row in group if row["final_certain"]]
        heatmap_hits = sum(row["heatmap_match"] for row in group)
        final_hits = sum(row["final_match"] for row in final)
        print(f"{label:14} heatmap {heatmap_hits:3}/{len(group):3} "
              f"({heatmap_hits / len(group):.1%}) | final "
              f"{final_hits:3}/{len(final):3} "
              f"({final_hits / len(final):.1%})" if final else
              f"{label:14} heatmap {heatmap_hits:3}/{len(group):3} | final 0/0")

    print("BY CLASS")
    for name, group in sorted(by_class.items()):
        summarize(name, group)
    print("\nBY REQUESTED COUNT")
    for target, group in sorted(by_target.items()):
        summarize(str(target), group)
    print("\nHUMAN AND VLM VERSUS CERTAIN FINAL IMAGE")
    for category, number in sorted(categories.items()):
        print(f"{category}: {number}")

    path = args.csv_path.with_name("vlm_errors.csv")
    fields = ["id", "class", "target", "fold", "count", "human_heatmap_count",
              "final_count", "final_status", "heatmap_match", "final_match", "answer"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in errors)
    print(f"\nSaved {len(errors)} disagreement rows to {path}")


if __name__ == "__main__":
    main()
