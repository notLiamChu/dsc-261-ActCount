"""Create a revised review JSON without changing the archived original."""

from __future__ import annotations

import json
from pathlib import Path


here = Path(__file__).resolve().parent
source = here / "sd35-v3-reviews.json"
destination = here / "sd35-v3-reviews-corrected-2026-11-19.json"
corrections = json.loads((here / "label_corrections.json").read_text(encoding="utf-8"))
rows = json.loads(source.read_text(encoding="utf-8"))
by_id = {row["id"]: row for row in rows}
for correction in corrections:
    row = by_id[correction["id"]]
    if row["observed_count"] != correction["original_observed_count"]:
        raise ValueError(f"Original count differs for {row['id']}")
    row["observed_count"] = correction["corrected_observed_count"]
    row["annotation_status"] = ("correct" if row["observed_count"] == row["target_count"]
                                else "incorrect")
destination.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {destination} with {len(corrections)} correction(s)")
