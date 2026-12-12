"""Score frozen Molmo counts against final images, per stage/class/requested count."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from timecourse_common import STAGES, load_test_rows


def auc(values: list[tuple[float, bool]]) -> float | None:
    positives = [score for score, label in values if label]
    negatives = [score for score, label in values if not label]
    if not positives or not negatives:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))


def summarize(rows: list[dict], grouping: str, key: str) -> dict:
    parsed = [r for r in rows if r["vlm_count"] is not None]
    within = defaultdict(list)
    for row in parsed:
        within[(row["object_class"], row["target_count"])].append((row["correctness_score"], row["final_correct"]))
    pairs = [(p, n) for cell in within.values() for p, yp in cell if yp for n, yn in cell if not yn]
    return {"grouping": grouping, "group": key, "n": len(rows), "parsed": len(parsed),
            "final_count_exact_n": sum(r["final_count_exact"] for r in rows),
            "final_count_exact": sum(r["final_count_exact"] for r in rows) / len(rows),
            "final_count_mae_parsed": sum(abs(r["vlm_count"] - r["final_count"]) for r in parsed) / len(parsed) if parsed else None,
            "correctness_accuracy_n": sum(r["correctness_match"] for r in rows),
            "correctness_accuracy": sum(r["correctness_match"] for r in rows) / len(rows),
            "correctness_auc_parsed": auc([(r["correctness_score"], r["final_correct"]) for r in parsed]),
            "within_cell_auc_parsed": (sum((p > n) + 0.5 * (p == n) for p, n in pairs) / len(pairs)) if pairs else None,
            "within_cell_pairs": len(pairs),
            "tp": sum(r["predicted_correct"] is True and r["final_correct"] for r in parsed),
            "tn": sum(r["predicted_correct"] is False and not r["final_correct"] for r in parsed),
            "fp": sum(r["predicted_correct"] is True and not r["final_correct"] for r in parsed),
            "fn": sum(r["predicted_correct"] is False and r["final_correct"] for r in parsed)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/molmo2-timecourse"))
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    selected, _ = load_test_rows(args.input_dir, args.fold)
    selected_by_id = {r["id"]: r for r in selected}
    all_rows = []
    for stage in STAGES:
        path = args.run_dir / f"stage-{stage:03d}" / "predictions.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(records) != len(selected) or {r["id"] for r in records} != set(selected_by_id):
            raise ValueError(f"Stage {stage}: expected {len(selected)} distinct fold-{args.fold} test predictions")
        config = json.loads((path.parent / "run_config.json").read_text())
        if config["fold"] != args.fold or config["stage"] != stage:
            raise ValueError(f"Stage {stage}: mismatched run config")
        for record in records:
            review = selected_by_id[record["id"]]
            count = record["count"]
            predicted_correct = count == review["target_count"] if count is not None else None
            all_rows.append({"stage": stage, "fold": args.fold, "id": record["id"],
                             "object_class": review["object_class"], "target_count": review["target_count"],
                             "final_count": review["final_count"], "final_correct": review["final_correct"],
                             "vlm_count": count, "predicted_correct": predicted_correct,
                             "final_count_exact": count == review["final_count"] if count is not None else False,
                             "correctness_match": predicted_correct == review["final_correct"] if count is not None else False,
                             "correctness_score": -abs(count - review["target_count"]) if count is not None else None,
                             "basis_reference": review["basis_reference"], "answer": record["answer"]})
    all_rows.sort(key=lambda r: (r["stage"], r["id"]))
    summary = []
    for stage in STAGES:
        stage_rows = [r for r in all_rows if r["stage"] == stage]
        summary.append({"stage": stage, **summarize(stage_rows, "all", "all")})
        nonref = [r for r in stage_rows if not r["basis_reference"]]
        summary.append({"stage": stage, **summarize(nonref, "all_excluding_PCA_reference", "all")})
        for cls in sorted({r["object_class"] for r in stage_rows}):
            summary.append({"stage": stage, **summarize([r for r in stage_rows if r["object_class"] == cls], "class", cls)})
        for count in sorted({r["target_count"] for r in stage_rows}):
            summary.append({"stage": stage, **summarize([r for r in stage_rows if r["target_count"] == count], "requested_count", str(count))})
        for cls, count in sorted({(r["object_class"], r["target_count"]) for r in stage_rows}):
            summary.append({"stage": stage, **summarize([r for r in stage_rows if r["object_class"] == cls and r["target_count"] == count], "class_x_count", f"{cls}|{count}")})
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.run_dir / "predictions_all_stages.csv", all_rows)
    write_csv(args.run_dir / "summary_all_stages.csv", summary)
    (args.run_dir / "summary_all_stages.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        if row["grouping"] == "all":
            print(f"{row['stage']:2}% n={row['n']} parsed={row['parsed']} final-exact={row['final_count_exact']:.3f} "
                  f"correctness-accuracy={row['correctness_accuracy']:.3f} AUC={row['correctness_auc_parsed']}")
    print(f"Wrote predictions and summaries to {args.run_dir}")


if __name__ == "__main__":
    main()
