"""Score frozen-VLM predictions against human heatmap and final-image counts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from run_vlm_count import load_cards


def auc(labels: list[int], scores: list[float]) -> float | None:
    positive = [s for y, s in zip(labels, scores) if y]
    negative = [s for y, s in zip(labels, scores) if not y]
    if not positive or not negative:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (
        len(positive) * len(negative)
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    args = p.parse_args()
    expected_cards = {r["id"]: r for r in load_cards(args.input_dir, args.split)}
    annotations = {r["id"]: r for r in json.loads(
        (args.input_dir / "annotations.json").read_text(encoding="utf-8-sig")
    )["annotations"]}
    reviews = {r["id"]: r for r in json.loads(
        (args.input_dir / "final_reviews.json").read_text(encoding="utf-8-sig")
    )}
    records = {}
    configs = []
    for shard_dir in sorted(args.run_dir.glob("shard-*")):
        config_file = shard_dir / "run_config.json"
        output_file = shard_dir / "predictions.jsonl"
        if not config_file.is_file() or not output_file.is_file():
            raise FileNotFoundError(f"Missing shard output in {shard_dir}")
        config = json.loads(config_file.read_text(encoding="utf-8"))
        if config["split"] != args.split:
            raise ValueError(f"Unexpected split in {shard_dir}")
        configs.append(config)
        for line in output_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sample_id = row["id"]
            if sample_id not in expected_cards or sample_id in records:
                raise ValueError(f"Unexpected or duplicate sample ID: {sample_id}")
            if row["class"] != expected_cards[sample_id]["class"]:
                raise ValueError(f"Class mismatch: {sample_id}")
            records[sample_id] = row
    if not configs or len(configs) != configs[0]["num_shards"]:
        raise ValueError("Shard count mismatch")
    if ({c["shard"] for c in configs} != set(range(len(configs)))
            or any({k: v for k, v in c.items() if k != "shard"}
                   != {k: v for k, v in configs[0].items() if k != "shard"}
                   for c in configs)):
        raise ValueError("Inconsistent shard configurations")
    missing = set(expected_cards) - set(records)
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions; first IDs: {sorted(missing)[:10]}")

    rows = []
    for sample_id in sorted(records):
        prediction = records[sample_id]
        review = reviews[sample_id]
        human = annotations[sample_id]
        count = prediction["count"]
        if count is not None and (not isinstance(count, int) or count < 0):
            raise ValueError(f"Bad count for {sample_id}: {count}")
        rows.append({**prediction, "target": review["target_count"],
                     "human_heatmap_count": human["apparent_count"],
                     "final_count": review["observed_count"],
                     "final_status": review["annotation_status"]})
    parsed = [r for r in rows if r["count"] is not None]
    final = [r for r in rows if r["final_status"] != "uncertain"
             and r["final_count"] is not None]
    final_parsed = [r for r in final if r["count"] is not None]
    labels = [int(r["final_count"] == r["target"]) for r in final_parsed]
    scores = [-abs(r["count"] - r["target"]) for r in final_parsed]
    groups = defaultdict(list)
    for row, label, score in zip(final_parsed, labels, scores):
        group = (row["class"], row["target"], row["fold"] if args.split == "dev" else "test")
        groups[group].append((label, score))
    wins = pairs = 0.0
    for group in groups.values():
        for positive in (s for y, s in group if y):
            for negative in (s for y, s in group if not y):
                wins += (positive > negative) + 0.5 * (positive == negative)
                pairs += 1
    result = {
        "model_id": configs[0]["model_id"], "split": args.split,
        "n_maps": len(rows), "n_parsed": len(parsed), "n_final_certain": len(final),
        "n_final_parsed": len(final_parsed),
        "heatmap_exact_all": sum(r["count"] == r["human_heatmap_count"] for r in rows) / len(rows),
        "heatmap_exact_parsed": sum(r["count"] == r["human_heatmap_count"] for r in parsed) / len(parsed) if parsed else None,
        "final_exact_all": sum(r["count"] == r["final_count"] for r in final) / len(final),
        "final_exact_parsed": sum(r["count"] == r["final_count"] for r in final_parsed) / len(final_parsed) if final_parsed else None,
        "final_mae_parsed": sum(abs(r["count"] - r["final_count"]) for r in final_parsed) / len(final_parsed) if final_parsed else None,
        "correctness_auc_parsed": auc(labels, scores),
        "same_cell_auc_parsed": wins / pairs if pairs else None,
        "same_cell_pairs_parsed": int(pairs),
        "human_final_exact": sum(r["human_heatmap_count"] == r["final_count"] for r in final) / len(final),
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.run_dir / "predictions_merged.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
