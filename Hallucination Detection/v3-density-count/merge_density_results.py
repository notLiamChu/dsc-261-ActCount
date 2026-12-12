"""Combine completed point-density array tasks and print CV/test summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_density_count import MODELS, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    records = []
    for task in range(6):
        path = args.run_dir / f"task-{task}" / "predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8", newline="") as f:
            chunk = list(csv.DictReader(f))
        if not chunk or {int(r["task"]) for r in chunk} != {task}:
            raise ValueError(f"Invalid task output: {path}")
        for r in chunk:
            r["target"] = int(r["target"])
            r["heatmap_count"] = int(r["heatmap_count"])
            r["final_count"] = int(r["final_count"]) if r["final_count"] else None
            r["prediction"] = float(r["prediction"])
        records.extend(chunk)
    result = {}
    for name, subset in (("cv", [r for r in records if int(r["task"]) < 5]),
                         ("test", [r for r in records if int(r["task"]) == 5])):
        by_model = {m: [r for r in subset if r["model"] == m] for m in (*MODELS, "human-heatmap", "target-only")}
        ids = [set(r["id"] for r in rows) for rows in by_model.values()]
        if len(set(map(frozenset, ids))) != 1 or len(ids[0]) != len(by_model[MODELS[0]]):
            raise ValueError(f"Incomplete or duplicate {name} predictions")
        result[name] = [summarize(subset, model) for model in by_model]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "metrics_merged.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, metrics in result.items():
        print(name.upper())
        for m in metrics:
            print(f"  {m['model']:<14} n={m['n_final']:<3} final exact={m['final_exact']:.3f} "
                  f"MAE={m['final_mae']:.3f} AUC={m['correctness_auc']} "
                  f"within-cell={m['within_cell_auc']}")


if __name__ == "__main__":
    main()
