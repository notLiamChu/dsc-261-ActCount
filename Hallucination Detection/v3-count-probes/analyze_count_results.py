"""Audit merged v3 count-probe predictions without loading feature tensors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def pair_auc(rows: list[dict], *, match_fold: bool) -> tuple[float | None, int]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["object_class"], int(row["target_count"]))
        if match_fold:
            key += (row["fold"],)
        groups[key].append(row)
    wins = pairs = 0
    for group in groups.values():
        positive = [float(row["correct_score"]) for row in group
                    if int(row["observed_count"]) == int(row["target_count"])]
        negative = [float(row["correct_score"]) for row in group
                    if int(row["observed_count"]) != int(row["target_count"])]
        for p in positive:
            for n in negative:
                wins += (p > n) + 0.5 * (p == n)
                pairs += 1
    return (wins / pairs if pairs else None), pairs


def auc(labels: list[int], scores: list[float]) -> float:
    positive = [score for label, score in zip(labels, scores) if label]
    negative = [score for label, score in zip(labels, scores) if not label]
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (
        len(positive) * len(negative))


def prompt_correctness_prior(fit_rows: list[dict], eval_rows: list[dict],
                             *, by_class: bool) -> tuple[float, float]:
    counts: dict[tuple, Counter] = defaultdict(Counter)
    for row in fit_rows:
        key = (row["object_class"], int(row["target_count"])) if by_class else (int(row["target_count"]),)
        counts[key][int(row["observed_count"]) == int(row["target_count"])] += 1
    labels, scores = [], []
    for row in eval_rows:
        key = (row["object_class"], int(row["target_count"])) if by_class else (int(row["target_count"]),)
        cell = counts[key]
        labels.append(int(row["observed_count"]) == int(row["target_count"]))
        scores.append((cell[True] + 1) / (sum(cell.values()) + 2))
    return auc(labels, scores), sum((score >= 0.5) == label for score, label in zip(scores, labels)) / len(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    args = parser.parse_args()
    summaries = json.loads((args.result_dir / "metrics_all_stages.json").read_text())
    with (args.result_dir / "predictions_all_stages.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    groups: dict[tuple[int, str, str], list[dict]] = defaultdict(list)
    keys = set()
    for row in predictions:
        stage = int(row["stage"])
        key = (stage, row["model"], row["split"])
        unique = (row["id"], *key)
        if unique in keys:
            raise ValueError(f"Duplicate prediction: {unique}")
        keys.add(unique)
        groups[key].append(row)
    print(f"{len(summaries)} summaries; {len(predictions)} unique predictions")
    print("stage model          split   n  MAE  exact  corr-AUC  bal-acc  cell-AUC  pairs  same-fold-cell-AUC  pairs")
    for summary in summaries:
        for split, metrics_key in (("dev", "cv"), ("test", "test")):
            stage, model = summary["stage"], summary["model"]
            rows = groups[(stage, model, split)]
            m = summary[metrics_key]
            if len(rows) != m["n"]:
                raise ValueError(f"Prediction count mismatch: {stage}, {model}, {split}")
            fold_auc, fold_pairs = pair_auc(rows, match_fold=split == "dev")
            print(f"{stage:>3}% {model:13} {split:5} {len(rows):3} "
                  f"{m['count_mae']:.3f} {m['count_exact']:.3f} "
                  f"{m['correctness_auroc']:.3f} {m['correctness_balanced_accuracy']:.3f} "
                  f"{m['within_cell_auroc']:.3f} {m['within_cell_pairs']:5} "
                  f"{fold_auc:.3f} {fold_pairs:5}")
    reference = groups[(0, "target", "dev")], groups[(0, "target", "test")]
    for split, rows in zip(("dev", "test"), reference):
        labels = Counter("correct" if int(r["observed_count"]) == int(r["target_count"])
                         else "incorrect" for r in rows)
        by_count = defaultdict(Counter)
        for row in rows:
            target = int(row["target_count"])
            by_count[target]["correct" if int(row["observed_count"]) == target else "incorrect"] += 1
        print(f"{split} labels: {dict(labels)}; by requested count: "
              f"{dict(sorted((k, dict(v)) for k, v in by_count.items()))}")
        observed = defaultdict(Counter)
        for row in rows:
            observed[int(row["target_count"])][int(row["observed_count"])] += 1
        print(f"{split} observed-count distribution by target: "
              f"{dict(sorted((k, dict(sorted(v.items()))) for k, v in observed.items()))}")
    test_cells = defaultdict(list)
    for row in reference[1]:
        test_cells[(row["object_class"], int(row["target_count"]))].append(row)
    mixed_cells = sum(any(int(r["observed_count"]) == int(r["target_count"]) for r in cell)
                      and any(int(r["observed_count"]) != int(r["target_count"]) for r in cell)
                      for cell in test_cells.values())
    print(f"Held-out test has {mixed_cells} cells with both outcomes, of {len(test_cells)} cells")
    dev_rows, test_rows = reference
    for by_class, name in ((False, "count-only"), (True, "class/count")):
        labels, cv_scores = [], []
        for fold in sorted({row["fold"] for row in dev_rows}):
            fit = [row for row in dev_rows if row["fold"] != fold]
            evaluation = [row for row in dev_rows if row["fold"] == fold]
            counts = defaultdict(Counter)
            for row in fit:
                key = (row["object_class"], int(row["target_count"])) if by_class else (int(row["target_count"]),)
                counts[key][int(row["observed_count"]) == int(row["target_count"])] += 1
            for row in evaluation:
                key = (row["object_class"], int(row["target_count"])) if by_class else (int(row["target_count"]),)
                cell = counts[key]
                labels.append(int(row["observed_count"]) == int(row["target_count"]))
                cv_scores.append((cell[True] + 1) / (sum(cell.values()) + 2))
        test_auc, test_accuracy = prompt_correctness_prior(dev_rows, test_rows, by_class=by_class)
        print(f"Exploratory {name} correctness prior: CV AUC={auc(labels, cv_scores):.3f}, "
              f"CV accuracy={sum((score >= 0.5) == label for score, label in zip(cv_scores, labels)) / len(labels):.3f}, "
              f"test AUC={test_auc:.3f}, test accuracy={test_accuracy:.3f}")
    for summary in summaries:
        cv = summary["cv"]
        cv["pooled_cross_fold_within_cell_auroc"] = cv["within_cell_auroc"]
        cv["pooled_cross_fold_within_cell_pairs"] = cv["within_cell_pairs"]
        corrected, pairs = pair_auc(groups[(summary["stage"], summary["model"], "dev")], match_fold=True)
        cv["within_cell_auroc"] = corrected
        cv["within_cell_pairs"] = pairs
    audited = args.result_dir / "metrics_audited.json"
    audited.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote corrected CV within-cell metrics to {audited}")


if __name__ == "__main__":
    main()
