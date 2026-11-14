"""Build the fixed 600-sample SD3.5 Medium numeracy manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path


CLASSES = (
    ("apple", "apples"),
    ("cup", "cups"),
    ("bottle", "bottles"),
    ("book", "books"),
    ("chair", "chairs"),
    ("backpack", "backpacks"),
    ("umbrella", "umbrellas"),
    ("cat", "cats"),
    ("dog", "dogs"),
    ("toy car", "toy cars"),
)
COUNTS = (3, 4, 5, 6)
REPLICATES = 15
WORDS = {3: "three", 4: "four", 5: "five", 6: "six"}
VERSION = "sd35-numeracy-smoke-v3"
FIELDS = ("id", "prompt", "object_class", "target_count", "replicate", "seed")


def unique_seed(object_class: str, count: int, replicate: int) -> int:
    key = f"{VERSION}|{object_class}|{count}|{replicate}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") & ((1 << 63) - 1)


def rows() -> list[dict[str, str | int]]:
    output = []
    for replicate in range(REPLICATES):
        for singular, plural in CLASSES:
            for count in COUNTS:
                output.append({
                    "id": f"{len(output):04d}",
                    "prompt": (
                        f"A studio photograph of exactly {WORDS[count]} {plural} "
                        "on a plain white background. Each subject is fully visible, "
                        "separate from the others, and easy to count. No other objects or text."
                    ),
                    "object_class": singular,
                    "target_count": count,
                    "replicate": replicate,
                    "seed": unique_seed(singular, count, replicate),
                })
    seeds = [row["seed"] for row in output]
    if len(output) != 600 or len(seeds) != len(set(seeds)):
        raise RuntimeError("Manifest count or seed uniqueness check failed")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("prompts/numeracy_smoke_v3.csv"))
    args = parser.parse_args()
    data = rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(data)
    print(f"Wrote {len(data)} rows, {len(set(row['seed'] for row in data))} unique seeds: {args.output}")


if __name__ == "__main__":
    main()
