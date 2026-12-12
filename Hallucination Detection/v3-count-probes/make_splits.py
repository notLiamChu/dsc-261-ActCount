"""Create a label-blind 120/480 split balanced across the 40 prompt cells."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("splits.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reviews = json.loads(args.reviews.read_text(encoding="utf-8-sig"))
    if len(reviews) != 600 or len({r["id"] for r in reviews}) != 600:
        raise ValueError("Expected 600 distinct reviewed samples")
    cells: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in reviews:
        cells[(row["object_class"], int(row["target_count"]))].append(row)
    if len(cells) != 40 or any(len(rows) != 15 for rows in cells.values()):
        raise ValueError("Expected 40 class/count cells with 15 samples each")
    rng = random.Random(args.seed)
    assignments = []
    for cell_index, ((object_class, target_count), rows) in enumerate(sorted(cells.items())):
        rows = sorted(rows, key=lambda r: r["id"])
        rng.shuffle(rows)
        for rank, row in enumerate(rows):
            assignments.append({
                "id": row["id"],
                "object_class": object_class,
                "target_count": target_count,
                "split": "test" if rank < 3 else "dev",
                "fold": "" if rank < 3 else (rank - 3 + cell_index) % 5,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(assignments[0]))
        writer.writeheader()
        writer.writerows(sorted(assignments, key=lambda r: r["id"]))
    print(f"Wrote {args.output}: 480 dev, 120 held-out test; 3 test IDs per cell")


if __name__ == "__main__":
    main()
