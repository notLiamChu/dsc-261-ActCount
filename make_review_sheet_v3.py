"""Create a blank human-review sheet for the v3 final images."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from generate_v3 import SHARDS, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("prompts/numeracy_smoke_v3.csv"))
    parser.add_argument("--output", type=Path, default=Path("reviews_v3_template.csv"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to replace existing review sheet: {args.output}")
    samples = read_manifest(args.manifest)
    fields = ("id", "image_path", "object_class", "target_count", "replicate", "seed",
              "observed_count", "review_status", "note")
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, sample in enumerate(samples):
            writer.writerow({
                "id": sample["id"],
                "image_path": f"cell-{index % SHARDS:02d}/{sample['id']}.png",
                "object_class": sample["object_class"],
                "target_count": sample["target_count"],
                "replicate": sample["replicate"],
                "seed": sample["seed"],
                "observed_count": "",
                "review_status": "",  # clear, ambiguous, or unusable
                "note": "",
            })
    print(f"Wrote {len(samples)} blank reviews to {args.output}")


if __name__ == "__main__":
    main()
