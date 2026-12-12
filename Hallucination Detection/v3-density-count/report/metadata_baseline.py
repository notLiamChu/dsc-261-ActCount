"""Fold-safe prompt metadata correctness priors on the density-probe subset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def auc(labels: list[int], scores: list[float]) -> float:
    positive = [s for y, s in zip(labels, scores) if y]
    negative = [s for y, s in zip(labels, scores) if not y]
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (
        len(positive) * len(negative)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=Path(__file__).resolve().parents[1] / "input"
    )
    parser.add_argument(
        "--run-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "runs" / "density-array-24218867",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("metadata_baseline.json")
    )
    args = parser.parse_args()
    annotations = json.loads((args.input_dir / "annotations.json").read_text(encoding="utf-8-sig"))[
        "annotations"
    ]
    reviews = {r["id"]: r for r in json.loads(
        (args.input_dir / "final_reviews.json").read_text(encoding="utf-8-sig")
    )}
    with (args.input_dir / "splits.csv").open(encoding="utf-8-sig", newline="") as file:
        splits = {r["id"]: r for r in csv.DictReader(file)}
    labeled = {}
    for annotation in annotations:
        review = reviews[annotation["id"]]
        if (annotation["uncountable"] or review["annotation_status"] == "uncertain"
                or review["observed_count"] is None):
            continue
        split = splits[annotation["id"]]
        labeled[annotation["id"]] = {
            "id": annotation["id"],
            "class": annotation["object_class"],
            "target": int(review["target_count"]),
            "correct": int(review["observed_count"] == review["target_count"]),
            "split": split["split"],
            "fold": split["fold"],
        }
    evaluation = {"CV": [], "Test": []}
    for task in range(6):
        with (args.run_dir / f"task-{task}" / "predictions.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            rows = [r for r in csv.DictReader(file) if r["model"] == "human-heatmap"
                    and r["final_status"] != "uncertain" and r["final_count"]]
        split = "CV" if task < 5 else "Test"
        for row in rows:
            assert row["id"] in labeled
            assert int(row["task"]) == task
            evaluation[split].append(labeled[row["id"]])
    assert len(evaluation["CV"]) == 347 and len(evaluation["Test"]) == 89
    assert len({r["id"] for r in evaluation["CV"] + evaluation["Test"]}) == 436

    result = {}
    for split, eval_rows in evaluation.items():
        for features in ("count", "class_count"):
            labels, scores = [], []
            for row in eval_rows:
                if split == "CV":
                    fit = [r for r in labeled.values() if r["split"] == "dev"
                           and r["fold"] != row["fold"]]
                else:
                    fit = [r for r in labeled.values() if r["split"] == "dev"]
                assert row["id"] not in {r["id"] for r in fit}
                key = ((row["class"], row["target"]) if features == "class_count"
                       else (row["target"],))
                cell = Counter(
                    r["correct"] for r in fit
                    if ((r["class"], r["target"]) if features == "class_count"
                        else (r["target"],)) == key
                )
                labels.append(row["correct"])
                scores.append((cell[1] + 1) / (sum(cell.values()) + 2))
            entry = {
                "n": len(eval_rows),
                "correctness_auc": auc(labels, scores),
                "accuracy_at_0.5": sum((s >= 0.5) == y for s, y in zip(scores, labels)) / len(labels),
                "brier": sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(labels),
                "same_fold_within_cell_auc": 0.5,
            }
            result[f"{split}_{features}"] = entry
            print(f"{split:4} {features:11} n={entry['n']:3} "
                  f"AUC={entry['correctness_auc']:.3f} "
                  f"accuracy={entry['accuracy_at_0.5']:.3f} "
                  f"Brier={entry['brier']:.3f}")
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
