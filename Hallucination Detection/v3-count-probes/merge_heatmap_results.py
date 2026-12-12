"""Merge six completed heatmap count-probe development-CV stages."""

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
    models = {"target", "prompt-hist", "energy-3", "energy-12", "energy-48", "energy-all"}
    for stage in (0, 10, 20, 30, 40, 50):
        folder = args.array_dir / f"stage-{stage}"
        stage_metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if {item["model"] for item in stage_metrics} != models:
            raise ValueError(f"Incomplete models at stage {stage}")
        if any(item["stage"] != stage or item["cv"]["n"] != 432 for item in stage_metrics):
            raise ValueError(f"Unexpected stage or sample count at {stage}")
        metrics.extend(stage_metrics)
        with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            stage_rows = list(csv.DictReader(stream))
        if len(stage_rows) != 432 * len(models):
            raise ValueError(f"Incomplete predictions at stage {stage}")
        predictions.extend(stage_rows)
    (args.array_dir / "metrics_all_stages.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.array_dir / "predictions_all_stages.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(f"Merged {len(metrics)} model-stage CV summaries")
    for item in metrics:
        m = item["cv"]
        print(f"{item['stage']:3}% {item['model']:13} "
              f"MAE={m['count_mae']:.3f} exact={m['count_exact']:.3f} "
              f"correctness-AUC={m['correctness_auroc']:.3f} "
              f"same-fold-cell-AUC={m['within_cell_auroc']:.3f}")


if __name__ == "__main__":
    main()
