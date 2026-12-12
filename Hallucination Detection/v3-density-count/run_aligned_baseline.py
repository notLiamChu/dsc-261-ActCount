"""Run the original direct CNN on one teammate fold's annotated test IDs."""

import argparse
import csv
import json
from pathlib import Path

import torch

from run_density_count import fit_predict, load_data

EXPECTED_TEST = (96, 98, 98, 98, 97)


def assignments(path: Path, fold: int) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    if len(all_rows) != 2700 or len({(r["fold"], r["id"]) for r in all_rows}) != 2700:
        raise ValueError("Expected 2700 unique fold/ID rows")
    rows = {r["id"]: r["role"] for r in all_rows if int(r["fold"]) == fold}
    if len(rows) != 540 or {r for r in rows.values()} != {"train", "val", "test"}:
        raise ValueError(f"Unexpected fold {fold} assignment")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("input"))
    parser.add_argument("--splits-long", type=Path, default=Path("splits_long.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    args.task = args.fold  # Keep the original CNN seed rule.
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    images, density, rows, _ = load_data(args.input_dir)
    role = assignments(args.splits_long, args.fold)
    train = [i for i, row in enumerate(rows) if role.get(row["id"]) == "train"]
    val = [i for i, row in enumerate(rows) if role.get(row["id"]) == "val"]
    test = [i for i, row in enumerate(rows) if role.get(row["id"]) == "test"]
    if (len(test) != EXPECTED_TEST[args.fold] or not train or not val or
            set(train) & set(val) or set(train) & set(test) or set(val) & set(test)):
        raise ValueError("Unexpected aligned train/val/test coverage")
    if any(rows[i]["final_status"] == "uncertain" or rows[i]["final_count"] is None for i in test):
        raise ValueError("A test review is uncertain")
    print(f"fold={args.fold} train={len(train)} val={len(val)} test={len(test)} "
          f"book-free/countable; seed={args.seed}; epochs={args.epochs}", flush=True)
    if args.validate_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / "predictions.csv"
    if prediction_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing fold results: {prediction_path}")
    predictions = fit_predict("direct-cnn", images, density, rows, train, test, args, torch.device("cuda"))
    if len(predictions) != len(test):
        raise ValueError("CNN prediction count mismatch")
    output = []
    for i, cnn_value in zip(test, predictions):
        row = rows[i]
        final_count = int(row["final_count"])
        actual_correct = final_count == row["target"]
        for model, value in (("human-heatmap", row["heatmap_count"]),
                             ("target-only", row["target"]),
                             ("direct-cnn", cnn_value)):
            predicted_count = round(float(value))
            predicted_correct = predicted_count == row["target"]
            output.append({"fold": args.fold, "id": row["id"], "class": row["class"],
                           "target_count": row["target"], "heatmap_count": row["heatmap_count"],
                           "final_count": final_count, "model": model,
                           "raw_prediction": float(value), "predicted_count": predicted_count,
                           "exact_final_count": predicted_count == final_count,
                           "actual_correct": actual_correct, "predicted_correct": predicted_correct,
                           "correctness_match": predicted_correct == actual_correct,
                           "basis_reference": row["basis_reference"]})
    with prediction_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    metrics = []
    for model in ("human-heatmap", "target-only", "direct-cnn"):
        subset = [r for r in output if r["model"] == model]
        exact = sum(r["exact_final_count"] for r in subset)
        correct = sum(r["correctness_match"] for r in subset)
        metrics.append({"fold": args.fold, "model": model, "n": len(subset),
                        "exact_final_count_n": exact, "exact_final_count": exact / len(subset),
                        "correctness_match_n": correct, "correctness_accuracy": correct / len(subset)})
        print(f"{model}: exact final count={exact}/{len(subset)} "
              f"correctness={correct}/{len(subset)}", flush=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
