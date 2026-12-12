"""List the test IDs shared by all three 20% heatmap baselines."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT / "splits_long.csv").open(encoding="utf-8-sig", newline="") as stream:
    splits = list(csv.DictReader(stream))
annotations = {r["id"]: r for r in json.loads((ROOT / "input" / "annotations.json").read_text())["annotations"]}
reviews = {r["id"]: r for r in json.loads((ROOT / "input" / "final_reviews.json").read_text())}
rows = []
for split in splits:
    if split["role"] != "test":
        continue
    sample_id = split["id"]
    annotation = annotations.get(sample_id)
    if annotation is None or annotation["uncountable"]:
        continue
    review = reviews[sample_id]
    if review["annotation_status"] == "uncertain" or review["observed_count"] is None:
        raise ValueError(f"Uncertain test review: {sample_id}")
    rows.append({"fold": split["fold"], "id": sample_id, "class": review["object_class"],
                 "requested_count": review["target_count"], "human_final_count": review["observed_count"]})
rows.sort(key=lambda r: (int(r["fold"]), r["id"]))
expected = (96, 98, 98, 98, 97)
if len(rows) != 487 or len({r["id"] for r in rows}) != 487:
    raise ValueError("Expected 487 unique aligned test IDs")
for fold, count in enumerate(expected):
    if sum(int(r["fold"]) == fold for r in rows) != count:
        raise ValueError(f"Unexpected test count for fold {fold}")
path = ROOT / "aligned_eval_ids.csv"
with path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"Wrote {len(rows)} aligned test IDs to {path}")
