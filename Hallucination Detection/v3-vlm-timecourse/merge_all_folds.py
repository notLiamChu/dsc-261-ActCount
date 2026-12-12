"""Merge five disjoint fold test sets into one 540-sample Molmo time course."""

import argparse
import csv
import json
from pathlib import Path

from score_timecourse import summarize, write_csv
from timecourse_common import STAGES, load_test_rows


def as_bool(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"Expected Boolean, got {value!r}")
    return value == "True"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/molmo2-timecourse-all-folds"))
    args = parser.parse_args()
    rows = []
    expected_by_stage = {stage: set() for stage in STAGES}
    for fold in range(5):
        selected, _ = load_test_rows(args.input_dir, fold)
        expected = {r["id"] for r in selected}
        if len(expected) != 108:
            raise ValueError(f"Fold {fold}: expected 108 IDs")
        path = args.runs_root / f"molmo2-timecourse-fold-{fold}" / "predictions_all_stages.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            fold_rows = list(csv.DictReader(stream))
        if len(fold_rows) != 108 * len(STAGES):
            raise ValueError(f"Fold {fold}: expected 648 predictions")
        for stage in STAGES:
            stage_rows = [r for r in fold_rows if int(r["stage"]) == stage]
            ids = {r["id"] for r in stage_rows}
            if len(stage_rows) != 108 or ids != expected or ids & expected_by_stage[stage]:
                raise ValueError(f"Fold {fold}, stage {stage}: missing, duplicate, or overlapping IDs")
            expected_by_stage[stage].update(ids)
        for row in fold_rows:
            if int(row["fold"]) != fold:
                raise ValueError(f"Wrong fold in {path}: {row['id']}")
            count = int(row["vlm_count"]) if row["vlm_count"] else None
            final_count = int(row["final_count"])
            target = int(row["target_count"])
            final_correct = as_bool(row["final_correct"])
            if final_correct != (final_count == target):
                raise ValueError(f"Incorrect final correctness label: {row['id']}")
            predicted_correct = count == target if count is not None else None
            checked = dict(row)
            checked.update(stage=int(row["stage"]), fold=fold, target_count=target,
                           final_count=final_count, final_correct=final_correct,
                           vlm_count=count, predicted_correct=predicted_correct,
                           final_count_exact=(count == final_count) if count is not None else False,
                           correctness_match=(predicted_correct == final_correct) if count is not None else False,
                           correctness_score=-abs(count - target) if count is not None else None,
                           basis_reference=as_bool(row["basis_reference"]))
            rows.append(checked)
    if len(rows) != 540 * len(STAGES) or any(len(ids) != 540 for ids in expected_by_stage.values()):
        raise ValueError("Expected 540 distinct test images at every stage")
    rows.sort(key=lambda r: (r["stage"], r["id"]))
    summary = []
    for stage in STAGES:
        stage_rows = [r for r in rows if r["stage"] == stage]
        summary.append({"stage": stage, **summarize(stage_rows, "all", "all")})
        for cls in sorted({r["object_class"] for r in stage_rows}):
            summary.append({"stage": stage, **summarize([r for r in stage_rows if r["object_class"] == cls], "class", cls)})
        for count in (3, 4, 5, 6):
            summary.append({"stage": stage, **summarize([r for r in stage_rows if r["target_count"] == count], "requested_count", str(count))})
        for cls in sorted({r["object_class"] for r in stage_rows}):
            for count in (3, 4, 5, 6):
                summary.append({"stage": stage, **summarize([r for r in stage_rows if r["object_class"] == cls and r["target_count"] == count], "class_x_count", f"{cls}|{count}")})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "predictions_all_stages.csv", rows)
    write_csv(args.output_dir / "summary_all_stages.csv", summary)
    (args.output_dir / "summary_all_stages.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    unified = [{"timestep_pct": r["stage"], "fold": r["fold"], "sample_id": r["id"],
                "class": r["object_class"], "requested_count": r["target_count"],
                "molmo_predicted_count": r["vlm_count"], "human_final_count": r["final_count"],
                "generation_correct": r["final_correct"], "molmo_predicted_correct": r["predicted_correct"],
                "correctness_match": r["correctness_match"]} for r in rows]
    write_csv(args.output_dir / "molmo2_all_folds_timecourse.csv", unified)
    for row in summary:
        if row["grouping"] == "all":
            print(f"{row['stage']:2}% n={row['n']} parsed={row['parsed']} "
                  f"final-exact={row['final_count_exact']:.3f} "
                  f"correctness={row['correctness_accuracy']:.3f} "
                  f"AUC={row['correctness_auc_parsed']:.3f}")
    print(f"Wrote {len(unified)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
