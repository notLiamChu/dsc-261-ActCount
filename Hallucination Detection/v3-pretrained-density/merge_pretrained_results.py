"""Merge five CV folds of the matched MobileNetV3 density experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_density_count import summarize
from run_pretrained_density import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    records, diagnostics = [], []
    for fold in range(5):
        path = args.run_dir / f"fold-{fold}"
        with (path / "predictions.csv").open(encoding="utf-8", newline="") as f:
            batch = list(csv.DictReader(f))
        if not batch or {int(r["task"]) for r in batch} != {fold}:
            raise ValueError(f"Missing or invalid predictions for fold {fold}")
        for row in batch:
            row["target"] = int(row["target"])
            row["heatmap_count"] = int(row["heatmap_count"])
            row["final_count"] = int(row["final_count"]) if row["final_count"] else None
            row["prediction"] = float(row["prediction"])
        records.extend(batch)
        diagnostics.extend(json.loads((path / "metrics.json").read_text())["diagnostics"])
    ids = [set(r["id"] for r in records if r["model"] == name) for name in MODELS]
    if ids[0] != ids[1] or len(ids[0]) != len(records) // 2:
        raise ValueError("Model outputs do not have identical unique validation IDs")
    metrics = [summarize(records, name) for name in MODELS]
    result = {"n_validation": len(ids[0]), "metrics": metrics, "diagnostics": diagnostics}
    (args.run_dir / "metrics_merged.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for m in metrics:
        ds = [d for d in diagnostics if d["model"] == m["model"]]
        print(f"{m['model']:<14} heatmap exact={m['heatmap_exact']:.3f} "
              f"final exact={m['final_exact']:.3f} MAE={m['final_mae']:.3f} "
              f"AUC={m['correctness_auc']:.3f} within-cell={m['within_cell_auc']:.3f} "
              f"train-heatmap-MAE={sum(d['train_heatmap_mae'] for d in ds)/5:.3f}")


if __name__ == "__main__":
    main()
