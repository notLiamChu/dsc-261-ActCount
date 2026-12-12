"""Export stage-wise Molmo confusion tables from predictions_all_stages.csv."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from timecourse_common import STAGES

COUNT_BINS = ("<=2", "3", "4", "5", "6", "7", "8", ">=9")
PRED_BINS = COUNT_BINS + ("UNCERTAIN",)


def count_bin(value: str) -> str:
    count = int(value)
    return "<=2" if count <= 2 else ">=9" if count >= 9 else str(count)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    with (args.run_dir / "predictions_all_stages.csv").open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    if len(predictions) != 108 * len(STAGES):
        raise ValueError("Expected 108 predictions at each of six stages")
    long_rows = []
    correctness_rows = []
    for stage in STAGES:
        stage_rows = [r for r in predictions if int(r["stage"]) == stage]
        if len(stage_rows) != 108 or len({r["id"] for r in stage_rows}) != 108:
            raise ValueError(f"Unexpected IDs at stage {stage}")
        counts = Counter((count_bin(r["final_count"]), count_bin(r["vlm_count"]) if r["vlm_count"] else "UNCERTAIN")
                         for r in stage_rows)
        if sum(counts.values()) != 108:
            raise ValueError(f"Confusion total mismatch at stage {stage}")
        wide = []
        for actual in COUNT_BINS:
            wide.append({"human_final_count": actual,
                         **{predicted: counts[(actual, predicted)] for predicted in PRED_BINS}})
            for predicted in PRED_BINS:
                long_rows.append({"stage": stage, "human_final_count": actual,
                                  "molmo_predicted_count": predicted, "n": counts[(actual, predicted)]})
        write_csv(args.run_dir / f"count_confusion_{stage:03d}.csv", wide)
        for actual_correct in ("True", "False"):
            for predicted_correct in ("True", "False", "UNCERTAIN"):
                n = sum(r["final_correct"] == actual_correct and
                        (r["predicted_correct"] or "UNCERTAIN") == predicted_correct
                        for r in stage_rows)
                correctness_rows.append({"stage": stage, "final_correct": actual_correct,
                                         "molmo_predicted_correct": predicted_correct, "n": n})
    write_csv(args.run_dir / "count_confusion_long.csv", long_rows)
    write_csv(args.run_dir / "correctness_confusion_long.csv", correctness_rows)
    with (args.run_dir / "summary_all_stages.csv").open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    for grouping, name in (("all", "overall_by_stage.csv"),
                           ("all_excluding_PCA_reference", "overall_excluding_PCA_reference.csv"),
                           ("class", "by_class.csv"),
                           ("requested_count", "by_requested_count.csv"),
                           ("class_x_count", "by_class_and_count.csv")):
        selected = [r for r in summary if r["grouping"] == grouping]
        if len(selected) != len(STAGES) * (10 if grouping == "class" else 4 if grouping == "requested_count" else 40 if grouping == "class_x_count" else 1):
            raise ValueError(f"Unexpected summary size for {grouping}: {len(selected)}")
        write_csv(args.run_dir / name, selected)
    print(f"Wrote confusion and chart-ready CSV tables to {args.run_dir}")


if __name__ == "__main__":
    main()
