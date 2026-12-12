"""Compare blinded heatmap counts with reviewed final-image counts."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("--reviews", type=Path, default=Path("sd35-v3-reviews.json"))
    parser.add_argument("--corrections", type=Path, default=Path("label_corrections.json"))
    parser.add_argument("--show-errors", type=int, default=20)
    parser.add_argument("--probe-predictions", type=Path)
    args = parser.parse_args()
    data = json.loads(args.export.read_text(encoding="utf-8"))
    if data.get("schema") != "sd35-block20-pca48-blind-v1":
        raise ValueError("Unexpected annotation schema")
    truth = {r["id"]: r for r in json.loads(args.reviews.read_text(encoding="utf-8"))}
    if args.corrections.is_file():
        for correction in json.loads(args.corrections.read_text(encoding="utf-8")):
            row = truth[correction["id"]]
            if row["observed_count"] != correction["original_observed_count"]:
                raise ValueError(f"Original review changed for {correction['id']}")
            row["observed_count"] = correction["corrected_observed_count"]
            row["annotation_status"] = ("correct" if row["observed_count"] == row["target_count"]
                                        else "incorrect")
        print(f"Applied {len(json.loads(args.corrections.read_text(encoding='utf-8')))} visual label correction(s)")
    all_rows = data["annotations"]
    if len(all_rows) != 480 or len({(r["id"], r["stage"]) for r in all_rows}) != 480:
        raise ValueError("Expected 480 distinct cards")
    done = [r for r in all_rows if r["uncountable"] or isinstance(r["apparent_count"], int)]
    counted = [r for r in done if not r["uncountable"] and isinstance(r["apparent_count"], int)]
    print(f"Completed {len(done)}/480 cards; countable {len(counted)}, uncountable {len(done)-len(counted)}; "
          f"unique samples {len({r['id'] for r in done})}")
    print("Completed by stage:", dict(sorted(Counter(r["stage"] for r in done).items())))
    print("Counted by confidence:", dict(Counter(r["confidence"] for r in counted)))
    print("Center-point agreement:", sum(len(r["points"]) == r["apparent_count"] for r in counted),
          "/", len(counted))
    print("\nStage   n  exact  within1   MAE  bias  correctness  true-correct  target-as-count")
    for stage in (0, 10, 20, 30, 40, 50):
        rows = [r for r in counted if r["stage"] == stage]
        if not rows:
            continue
        n = len(rows)
        exact = sum(r["apparent_count"] == truth[r["id"]]["observed_count"] for r in rows)
        within = sum(abs(r["apparent_count"] - truth[r["id"]]["observed_count"]) <= 1 for r in rows)
        mae = sum(abs(r["apparent_count"] - truth[r["id"]]["observed_count"]) for r in rows) / n
        bias = sum(r["apparent_count"] - truth[r["id"]]["observed_count"] for r in rows) / n
        correct = sum((r["apparent_count"] == truth[r["id"]]["target_count"]) ==
                      (truth[r["id"]]["observed_count"] == truth[r["id"]]["target_count"]) for r in rows)
        true_correct = sum(truth[r["id"]]["observed_count"] == truth[r["id"]]["target_count"] for r in rows)
        target_exact = true_correct
        print(f"{stage:>3}% {n:>3} {exact/n:>6.1%} {within/n:>8.1%} {mae:>5.2f} {bias:>5.2f} "
              f"{correct/n:>11.1%} {true_correct/n:>12.1%} {target_exact/n:>15.1%}")
    by_confidence = defaultdict(list)
    for r in counted:
        by_confidence[r["confidence"]].append(r)
    print("\nExact count by confidence:")
    for name, rows in sorted(by_confidence.items()):
        exact = sum(r["apparent_count"] == truth[r["id"]]["observed_count"] for r in rows)
        print(f"  {name}: {exact}/{len(rows)} ({exact/len(rows):.1%})")
    by_id_stage = {(r["id"], r["stage"]): r for r in counted}
    print("\nMatched sample pairs across adjacent stages:")
    for early, late in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 50)):
        ids = sorted({id_ for id_, stage in by_id_stage if stage == early and (id_, late) in by_id_stage})
        if ids:
            early_hits = sum(by_id_stage[(id_, early)]["apparent_count"] == truth[id_]["observed_count"] for id_ in ids)
            late_hits = sum(by_id_stage[(id_, late)]["apparent_count"] == truth[id_]["observed_count"] for id_ in ids)
            print(f"  {early:>2}% -> {late:>2}%: n={len(ids)}, exact {early_hits} -> {late_hits}")
    if args.probe_predictions:
        with args.probe_predictions.open(encoding="utf-8", newline="") as stream:
            probes = list(csv.DictReader(stream))
        ids = {(r["id"], r["stage"]) for r in counted}
        print("\nEarlier MobileNet exact count on the same countable cards:")
        for stage in (0, 10, 20, 30, 40, 50):
            for model in ("energy-frozen", "signed3-tuned"):
                rows = [r for r in probes if int(r["stage"]) == stage and r["model"] == model
                        and (r["id"], stage) in ids]
                if rows:
                    exact = sum(int(r["count_rounded"]) == truth[r["id"]]["observed_count"] for r in rows)
                    print(f"  {stage:>2}% {model:<14} {exact}/{len(rows)} ({exact/len(rows):.1%})")
    errors = [r for r in counted if r["apparent_count"] != truth[r["id"]]["observed_count"]]
    print(f"\nDisagreements: {len(errors)}; showing first {min(args.show_errors, len(errors))}")
    for r in errors[:args.show_errors]:
        t = truth[r["id"]]
        print(f"  {r['id']} {r['stage']:>2}% {r['object_class']:<10} target={t['target_count']} "
              f"heatmap={r['apparent_count']} final={t['observed_count']} "
              f"confidence={r['confidence']} points={len(r['points'])}")


if __name__ == "__main__":
    main()
