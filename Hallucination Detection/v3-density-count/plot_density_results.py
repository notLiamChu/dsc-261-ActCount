"""Make report-ready SVG figures from the saved density-probe predictions.

Uses only the Python standard library. The figures show 20% Block 20 results,
not model performance at other denoising stages.

Example:
  python plot_density_results.py runs/density-array-24218867 --output-dir figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape


MODELS = ("direct-cnn", "point-unet", "human-heatmap", "target-only")
LABELS = {"direct-cnn": ("Direct", "CNN"), "point-unet": ("Point", "U-Net"),
          "human-heatmap": ("Human", "heatmap"), "target-only": ("Target", "only")}
COLORS = {"direct-cnn": "#C65D38", "point-unet": "#2675A5",
          "human-heatmap": "#258A69", "target-only": "#757F8C"}
INK = "#152334"
MUTED = "#526174"
GRID = "#DCE3EA"


class SVG:
    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                      f'viewBox="0 0 {width} {height}" role="img">',
                      '<rect width="100%" height="100%" fill="#FFFFFF"/>']

    def add(self, element: str):
        self.lines.append(element)

    def text(self, x, y, value, *, size=15, weight=400, fill=INK, anchor="start", extra=""):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial,Helvetica,sans-serif" '
                 f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" '
                 f'{extra}>{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, *, stroke=GRID, width=1, extra=""):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{stroke}" stroke-width="{width}" {extra}/>' )

    def rect(self, x, y, width, height, *, fill="none", stroke="none", sw=1, extra=""):
        self.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>' )

    def circle(self, x, y, radius, *, fill=INK, stroke="none", sw=1, extra=""):
        self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}" {extra}/>' )

    def save(self, path: Path):
        path.write_text("\n".join(self.lines + ["</svg>"]) + "\n", encoding="utf-8")


def load_predictions(run_dir: Path) -> list[dict]:
    rows = []
    for task in range(6):
        path = run_dir / f"task-{task}" / "predictions.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            chunk = list(csv.DictReader(stream))
        if not chunk or {int(r["task"]) for r in chunk} != {task}:
            raise ValueError(f"Missing or invalid task {task}: {path}")
        rows.extend(chunk)
    for row in rows:
        row["task"] = int(row["task"])
        row["target"] = int(row["target"])
        row["heatmap_count"] = int(row["heatmap_count"])
        row["final_count"] = int(row["final_count"]) if row["final_count"] else None
        row["prediction"] = float(row["prediction"])
    for model in MODELS:
        for split in ("CV", "Test"):
            subset = [r for r in rows if r["model"] == model and (r["task"] < 5) == (split == "CV")]
            expected = 384 if split == "CV" else 98
            if len(subset) != expected or len({r["id"] for r in subset}) != expected:
                raise ValueError(f"Unexpected {split} records for {model}: {len(subset)}")
    return rows


def auc(labels, scores):
    positive = [score for label, score in zip(labels, scores) if label]
    negative = [score for label, score in zip(labels, scores) if not label]
    if not positive or not negative:
        return math.nan
    return sum(float(p > n) + 0.5 * float(p == n) for p in positive for n in negative) / (len(positive) * len(negative))


def metric(rows: list[dict], model: str, split: str) -> dict:
    subset = [r for r in rows if r["model"] == model and (r["task"] < 5) == (split == "CV")]
    usable = [r for r in subset if r["final_status"] != "uncertain" and r["final_count"] is not None]
    labels = [r["final_count"] == r["target"] for r in usable]
    scores = [-abs(r["prediction"] - r["target"]) for r in usable]
    groups = defaultdict(list)
    for row, label, score in zip(usable, labels, scores):
        groups[(row["task"], row["class"], row["target"])].append((label, score))
    wins = ties = pairs = 0
    for group in groups.values():
        for positive, positive_score in group:
            if not positive:
                continue
            for negative, negative_score in group:
                if negative:
                    continue
                wins += positive_score > negative_score
                ties += positive_score == negative_score
                pairs += 1
    hits = sum(round(r["prediction"]) == r["final_count"] for r in usable)
    return {"split": split, "model": model, "n": len(usable), "exact_hits": hits,
            "final_exact": hits / len(usable),
            "final_mae": mean(abs(r["prediction"] - r["final_count"]) for r in usable),
            "correctness_auc": auc(labels, scores),
            "within_cell_auc": (wins + 0.5 * ties) / pairs if pairs else math.nan,
            "within_cell_pairs": pairs}


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = hits / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    radius = z / denominator * math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return center - radius, center + radius


def summary_figure(metrics: dict[tuple[str, str], dict], path: Path):
    svg = SVG(1600, 680)
    svg.add('<title>20 percent Block 20 count and correctness results</title>')
    svg.text(58, 55, "Early numeracy readout from Block 20 heatmaps", size=31, weight=700)
    svg.text(59, 83, "SD3.5 Medium · 20% denoising · five-fold CV and held-out test", size=17, fill=MUTED)
    svg.rect(60, 104, 15, 15, fill=INK)
    svg.text(82, 117, "CV", size=14, fill=MUTED)
    svg.rect(130, 104, 15, 15, fill=INK, extra='fill-opacity="0.35"')
    svg.text(152, 117, "Test", size=14, fill=MUTED)
    svg.text(159, 642, "Human = annotated heatmap count, not a trained model. Uncertain final reviews and PCA reference images excluded.", size=14, fill=MUTED)
    svg.text(159, 662, "Test within-cell AUC uses only 11 positive-negative pairs; treat it as exploratory. Lower MAE is better.", size=14, fill=MUTED)

    panels = [
        ("Exact final count", "Share with correct rounded count", "final_exact", 0, 1, (0, .25, .5, .75, 1), lambda v: f"{v:.0%}"),
        ("Final count MAE", "Mean absolute count error", "final_mae", 0, 1.1, (0, .25, .5, .75, 1), lambda v: f"{v:.2f}"),
        ("Within-cell AUROC", "Same class and requested count", "within_cell_auc", 0, 1, (0, .25, .5, .75, 1), lambda v: f"{v:.2f}"),
    ]
    for panel_number, (title, subtitle, field, low, high, ticks, display) in enumerate(panels):
        x0 = 58 + panel_number * 520
        w = 480
        top, bottom = 206, 514
        svg.rect(x0, 145, w, 430, fill="#FBFCFE", stroke="#E7ECF1", sw=1)
        svg.text(x0 + 22, 178, title, size=21, weight=700)
        svg.text(x0 + 22, 199, subtitle, size=13, fill=MUTED)
        axis_left, axis_right = x0 + 48, x0 + w - 16

        def yy(value):
            return bottom - (value - low) / (high - low) * (bottom - top)

        for tick in ticks:
            y = yy(tick)
            svg.line(axis_left, y, axis_right, y, stroke=GRID)
            svg.text(axis_left - 9, y + 4, f"{tick:.0%}" if field == "final_exact" else f"{tick:.2f}".rstrip("0").rstrip("."),
                     size=12, fill=MUTED, anchor="end")
        if field == "within_cell_auc":
            svg.line(axis_left, yy(.5), axis_right, yy(.5), stroke="#6A7582", width=1.5,
                     extra='stroke-dasharray="5 4"')
        for index, model in enumerate(MODELS):
            center = axis_left + 58 + index * 100
            color = COLORS[model]
            for split, dx, opacity in (("CV", -13, 1), ("Test", 13, .42)):
                m = metrics[(split, model)]
                value = m[field]
                bar_x, bar_w = center + dx - 11, 22
                bar_y = yy(value)
                svg.rect(bar_x, bar_y, bar_w, bottom - bar_y, fill=color, stroke=color, sw=1,
                         extra=f'fill-opacity="{opacity}"')
                if field == "final_exact":
                    lower, upper = wilson(m["exact_hits"], m["n"])
                    svg.line(center + dx, yy(upper), center + dx, yy(lower), stroke=INK, width=1.5)
                    svg.line(center + dx - 4, yy(upper), center + dx + 4, yy(upper), stroke=INK, width=1.5)
                    svg.line(center + dx - 4, yy(lower), center + dx + 4, yy(lower), stroke=INK, width=1.5)
                svg.text(center + dx, max(top + 13, bar_y - 8), display(value), size=11,
                         weight=700, fill=color, anchor="middle")
            line1, line2 = LABELS[model]
            svg.text(center, 542, line1, size=13, weight=600, anchor="middle")
            svg.text(center, 558, line2, size=13, weight=600, anchor="middle")
    svg.save(path)


def count_figure(rows: list[dict], path: Path):
    svg = SVG(1120, 720)
    svg.add('<title>Count compression in the 20 percent heatmap probes</title>')
    svg.text(75, 54, "Where the automatic counters lose numeracy", size=30, weight=700)
    svg.text(76, 81, "Out-of-fold development predictions · 20% Block 20 PCA48 heatmaps", size=16, fill=MUTED)
    x_left, x_right, y_top, y_bottom = 100, 1040, 132, 603
    x_min, x_max, y_min, y_max = 2, 9, 1.5, 9.5

    def xx(count):
        return x_left + (count - x_min) / (x_max - x_min) * (x_right - x_left)

    def yy(prediction):
        return y_bottom - (prediction - y_min) / (y_max - y_min) * (y_bottom - y_top)

    for tick in range(2, 10):
        x, y = xx(tick), yy(tick)
        svg.line(x, y_top, x, y_bottom, stroke=GRID)
        svg.line(x_left, y, x_right, y, stroke=GRID)
        svg.text(x, y_bottom + 24, tick, size=13, fill=MUTED, anchor="middle")
        svg.text(x_left - 17, y + 5, tick, size=13, fill=MUTED, anchor="end")
    svg.line(xx(2), yy(2), xx(9), yy(9), stroke=COLORS["human-heatmap"], width=3,
             extra='stroke-dasharray="7 6"')
    svg.text(940, 165, "ideal / human", size=13, weight=700, fill=COLORS["human-heatmap"])
    rng = random.Random(24218867)
    human_rows = [r for r in rows if r["model"] == "human-heatmap" and r["task"] < 5]
    sizes = {count: sum(r["heatmap_count"] == count for r in human_rows) for count in range(2, 10)}
    for count, n in sizes.items():
        svg.text(xx(count), 117, f"n={n}", size=12, fill=MUTED, anchor="middle")
    for model in ("direct-cnn", "point-unet"):
        color = COLORS[model]
        subset = [r for r in rows if r["model"] == model and r["task"] < 5]
        for row in subset:
            jitter = rng.uniform(-8, 8) + (-10 if model == "direct-cnn" else 10)
            svg.circle(xx(row["heatmap_count"]) + jitter, yy(row["prediction"]), 2.4,
                       fill=color, extra='fill-opacity="0.23"')
        line_points = []
        for count in range(2, 10):
            values = [r["prediction"] for r in subset if r["heatmap_count"] == count]
            if not values:
                continue
            x = xx(count) + (-10 if model == "direct-cnn" else 10)
            y = yy(mean(values))
            line_points.append((x, y))
        polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in line_points)
        svg.add(f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in line_points:
            svg.circle(x, y, 5.2, fill="white", stroke=color, sw=3)
    svg.text((x_left + x_right) / 2, 655, "Count annotated by human on heatmap", size=16, weight=600, anchor="middle")
    svg.text(37, (y_top + y_bottom) / 2, "Predicted count", size=16, weight=600, anchor="middle",
             extra=f'transform="rotate(-90 37 {(y_top + y_bottom) / 2:.1f})"')
    svg.circle(118, 688, 5, fill=COLORS["direct-cnn"])
    svg.text(132, 693, "Direct CNN", size=14)
    svg.circle(266, 688, 5, fill=COLORS["point-unet"])
    svg.text(280, 693, "Point U-Net", size=14)
    svg.text(524, 693, "Dots: individual predictions · connected circles: mean by human count", size=13, fill=MUTED)
    svg.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("figures"))
    args = p.parse_args()
    rows = load_predictions(args.run_dir)
    metrics = {(split, model): metric(rows, model, split)
               for split in ("CV", "Test") for model in MODELS}
    merged = args.run_dir / "metrics_merged.json"
    if merged.is_file():
        published = json.loads(merged.read_text(encoding="utf-8"))
        for split, section in (("CV", "cv"), ("Test", "test")):
            for original in published[section]:
                current = metrics[(split, original["model"])]
                for field in ("final_exact", "final_mae", "correctness_auc", "within_cell_auc"):
                    if not math.isclose(current[field], original[field], abs_tol=1e-9):
                        raise ValueError(f"Metric mismatch: {split} {original['model']} {field}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_figure(metrics, args.output_dir / "performance_summary.svg")
    count_figure(rows, args.output_dir / "count_compression_cv.svg")
    with (args.output_dir / "performance_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(metrics.values()))))
        writer.writeheader()
        writer.writerows(metrics.values())
    (args.output_dir / "index.html").write_text("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SD3.5 early numeracy figures</title>
<style>body{font:16px/1.5 system-ui,sans-serif;color:#152334;background:#f4f7fa;margin:0 auto;max-width:1200px;padding:24px}h1{line-height:1.2}figure{margin:24px 0;padding:18px;background:white;border:1px solid #dce3ea;border-radius:10px}img{display:block;width:100%;height:auto}figcaption{color:#526174;margin-top:12px}a{color:#185f89}</style>
<h1>SD3.5 early numeracy: initial results</h1>
<p>20% denoising, Block 20 cumulative PCA48 heatmaps. Human uses manually annotated heatmap counts; target-only predicts the requested count. Neither is a trained model.</p>
<figure><img src="performance_summary.svg" alt="Bar charts comparing exact count, count error, and within-cell AUROC for CNN, U-Net, human count, and target-only baseline in CV and test"><figcaption>Figure 1. Comparison against certain final-image reviews. CV has 347 examples; test has 89. Exact-count whiskers are Wilson 95% intervals. Test within-cell AUROC uses 11 pairs.</figcaption></figure>
<figure><img src="count_compression_cv.svg" alt="Scatter plot of predicted count versus human heatmap count"><figcaption>Figure 2. Out-of-fold development predictions versus the human heatmap count. The ideal diagonal shows what the human count predicts by definition. Counts above six have few examples.</figcaption></figure>
<p><a href="performance_summary.svg" download>Download Figure 1 SVG</a> · <a href="count_compression_cv.svg" download>Download Figure 2 SVG</a> · <a href="performance_summary.csv" download>Download values CSV</a></p>
<p>Interpretation caveats: uncertain final-image reviews and the 55 PCA reference IDs are excluded. Some heatmap annotations were revised after final counts were discussed. The held-out test has already been inspected, so further model selection should use development CV.</p>
</html>
""", encoding="utf-8")
    print(f"Saved {args.output_dir / 'performance_summary.svg'}")
    print(f"Saved {args.output_dir / 'count_compression_cv.svg'}")
    print(f"Saved {args.output_dir / 'performance_summary.csv'}")
    print(f"Saved {args.output_dir / 'index.html'}")


if __name__ == "__main__":
    main()
