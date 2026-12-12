"""Combine completed per-stage metrics and predictions from the Slurm array."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("array_dir", type=Path)
    args = parser.parse_args()
    metrics = []
    predictions = []
    expected_models = {"target", "prompt", "linear", "cnn", "conv-rfm-lite"}
    for stage in (0, 10, 20, 30, 40, 50):
        folder = args.array_dir / f"stage-{stage}"
        stage_metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if {item["model"] for item in stage_metrics} != expected_models:
            raise ValueError(f"Incomplete models at stage {stage}")
        if any(item["stage"] != stage for item in stage_metrics):
            raise ValueError(f"Stage mismatch in {folder}")
        metrics.extend(stage_metrics)
        with (folder / "predictions.csv").open("r", encoding="utf-8", newline="") as stream:
            stage_predictions = list(csv.DictReader(stream))
        if len(stage_predictions) != 540 * len(expected_models):
            raise ValueError(f"Incomplete predictions at stage {stage}")
        predictions.extend(stage_predictions)
    (args.array_dir / "metrics_all_stages.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.array_dir / "predictions_all_stages.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(f"Merged {len(metrics)} model-stage results")
    for item in metrics:
        cv, test = item["cv"], item["test"]
        print(f"{item['stage']:3}% {item['model']:13} "
              f"CV MAE={cv['count_mae']:.3f} exact={cv['count_exact']:.3f} "
              f"cell-AUC={cv['within_cell_auroc']:.3f} | "
              f"test MAE={test['count_mae']:.3f} exact={test['count_exact']:.3f}")


if __name__ == "__main__":
    main()
