"""Shared selection and parsing for the six-stage frozen Molmo experiment."""

import csv
import json
import re
from pathlib import Path

STAGES = (0, 10, 20, 30, 40, 50)
MODEL_ID = "allenai/Molmo2-4B"
PROMPT = (
    "This is a false-color visualization of a developing image, not a photo. "
    "How many distinct instances of {object_class} are apparent? Ignore background "
    "texture. Reply with one integer only, or UNCERTAIN if they cannot be counted."
)


def parse_count(answer: str) -> int | None:
    text = answer.strip().lower()
    if "uncertain" in text or "cannot" in text or "can't" in text:
        return None
    digits = [int(value) for value in re.findall(r"\b\d{1,2}\b", text)]
    if len(digits) == 1 and 0 <= digits[0] <= 30:
        return digits[0]
    if not digits:
        words = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
                 "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12}
        found = [value for word, value in words.items() if re.search(rf"\b{word}\b", text)]
        if len(found) == 1:
            return found[0]
    return None


def load_test_rows(input_dir: Path, fold: int = 0) -> tuple[list[dict], set[str]]:
    reviews = json.loads((input_dir / "reviews.json").read_text(encoding="utf-8-sig"))
    if len(reviews) != 600 or len({r["id"] for r in reviews}) != 600:
        raise ValueError("Expected 600 distinct final-image reviews")
    by_id = {r["id"]: r for r in reviews}
    with (input_dir / "splits_long.csv").open(encoding="utf-8-sig", newline="") as stream:
        splits = list(csv.DictReader(stream))
    if len(splits) != 2700 or len({(r["fold"], r["id"]) for r in splits}) != 2700:
        raise ValueError("Expected 2700 distinct fold/ID assignments")
    if {r["role"] for r in splits} != {"train", "val", "test"}:
        raise ValueError("Unexpected split roles")
    if {int(r["fold"]) for r in splits} != set(range(5)):
        raise ValueError("Expected five folds numbered 0-4")
    all_test = [r for r in splits if r["role"] == "test"]
    if len(all_test) != 540 or len({r["id"] for r in all_test}) != 540:
        raise ValueError("Expected 540 unique test IDs, once across the folds")
    for fold_number in range(5):
        if sum(int(r["fold"]) == fold_number for r in all_test) != 108:
            raise ValueError(f"Fold {fold_number} does not have 108 test IDs")
    omitted = set(by_id) - {r["id"] for r in all_test}
    if len(omitted) != 60 or any(by_id[s]["annotation_status"] != "uncertain" for s in omitted):
        raise ValueError("Expected 60 omitted uncertain final-image reviews")
    meta = json.loads((input_dir / "basis.pca48.json").read_text(encoding="utf-8"))
    reference = set(meta["reference_ids"])
    if len(reference) != 55:
        raise ValueError("Expected 55 PCA basis reference IDs")
    test = [r for r in all_test if int(r["fold"]) == fold]
    rows = []
    for assignment in test:
        review = by_id[assignment["id"]]
        if review["annotation_status"] not in ("correct", "incorrect"):
            raise ValueError(f"Uncertain test review: {assignment['id']}")
        count = int(review["observed_count"])
        target = int(review["target_count"])
        if (count == target) != (review["annotation_status"] == "correct"):
            raise ValueError(f"Inconsistent final review: {assignment['id']}")
        rows.append({"id": review["id"], "fold": int(assignment["fold"]),
                     "object_class": review["object_class"], "target_count": target,
                     "final_count": count, "final_correct": count == target,
                     "image_path": review["image_path"],
                     "basis_reference": review["id"] in reference})
    return sorted(rows, key=lambda r: r["id"]), reference
