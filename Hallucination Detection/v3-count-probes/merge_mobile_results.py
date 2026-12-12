"""Merge six prompt-blind MobileNet count-probe development stages."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("array_dir", type=Path)
    args = parser.parse_args()
    methods = {"energy-frozen", "energy-tuned", "signed3-frozen", "signed3-tuned"}
    metrics = []
    predictions = []
    for stage in (0, 10, 20, 30, 40, 50):
        folder = args.array_dir / f"stage-{stage}"
        current = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if len(current) != len(methods) or {item["model"] for item in current} != methods:
            raise ValueError(f"Incomplete models at stage {stage}")
        if any(item["stage"] != stage or item["cv"]["n"] != 432 for item in current):
            raise ValueError(f"Unexpected stage or sample count at {stage}")
        metrics.extend(current)
        with (folder / "predictions.csv").open(newline="", encoding="utf-8") as stream:
            stage_rows = list(csv.DictReader(stream))
        if len(stage_rows) != 432 * len(methods):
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
        print(f"{item['stage']:3}% {item['model']:15} "
              f"exact={m['count_exact']:.3f} MAE={m['count_mae']:.3f} "
              f"correctness-AUC={m['correctness_auroc']:.3f} "
              f"within-cell={m['within_cell_auroc']:.3f}")


if __name__ == "__main__":
    main()
