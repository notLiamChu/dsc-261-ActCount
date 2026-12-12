"""Validate and merge the five teammate-split CNN baseline folds."""

import argparse
import csv
import json
from pathlib import Path

MODELS = ("human-heatmap", "target-only", "direct-cnn")
EXPECTED_TEST = (96, 98, 98, 98, 97)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--aligned-ids", type=Path, default=Path("aligned_eval_ids.csv"))
    args = parser.parse_args()
    with args.aligned_ids.open(encoding="utf-8", newline="") as stream:
        expected_ids = list(csv.DictReader(stream))
    if len(expected_ids) != 487 or len({r["id"] for r in expected_ids}) != 487:
        raise ValueError("Expected 487 unique aligned IDs")
    all_rows = []
    all_ids = set()
    metrics = []
    for fold, n in enumerate(EXPECTED_TEST):
        path = args.run_dir / f"fold-{fold}" / "predictions.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        ids = {r["id"] for r in rows}
        expected_fold_ids = {r["id"] for r in expected_ids if int(r["fold"]) == fold}
        if (len(rows) != 3 * n or len(ids) != n or ids & all_ids or
                ids != expected_fold_ids or any(int(r["fold"]) != fold for r in rows)):
            raise ValueError(f"Fold {fold}: invalid prediction coverage")
        all_ids.update(ids)
        for sample_id in ids:
            if {r["model"] for r in rows if r["id"] == sample_id} != set(MODELS):
                raise ValueError(f"Fold {fold}, ID {sample_id}: missing model")
        all_rows.extend(rows)
        for model in MODELS:
            subset = [r for r in rows if r["model"] == model]
            hits = sum(r["exact_final_count"] == "True" for r in subset)
            correct = sum(r["correctness_match"] == "True" for r in subset)
            metrics.append({"fold": str(fold), "model": model, "n": len(subset),
                            "exact_final_count_n": hits, "exact_final_count": hits / len(subset),
                            "correctness_match_n": correct, "correctness_accuracy": correct / len(subset)})
    if len(all_ids) != 487:
        raise ValueError(f"Expected 487 unique aligned test IDs, found {len(all_ids)}")
    for model in MODELS:
        subset = [r for r in all_rows if r["model"] == model]
        hits = sum(r["exact_final_count"] == "True" for r in subset)
        correct = sum(r["correctness_match"] == "True" for r in subset)
        metrics.append({"fold": "all", "model": model, "n": len(subset),
                        "exact_final_count_n": hits, "exact_final_count": hits / len(subset),
                        "correctness_match_n": correct, "correctness_accuracy": correct / len(subset)})
    all_rows.sort(key=lambda r: (int(r["fold"]), r["id"], MODELS.index(r["model"])))
    write_csv(args.run_dir / "predictions_all_folds.csv", all_rows)
    write_csv(args.run_dir / "metrics_all_folds.csv", metrics)
    (args.run_dir / "metrics_all_folds.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    aligned = [r for r in all_rows if r["model"] == "human-heatmap"]
    write_csv(args.run_dir / "aligned_test_ids.csv", [
        {"fold": r["fold"], "id": r["id"], "class": r["class"],
         "requested_count": r["target_count"], "human_final_count": r["final_count"]}
        for r in aligned])
    for row in metrics:
        if row["fold"] in ("0", "all"):
            print(f"fold={row['fold']:>3} {row['model']:14} exact="
                  f"{row['exact_final_count_n']}/{row['n']} "
                  f"correctness={row['correctness_match_n']}/{row['n']}")
    print(f"Wrote 487 aligned test IDs to {args.run_dir}")


if __name__ == "__main__":
    main()
