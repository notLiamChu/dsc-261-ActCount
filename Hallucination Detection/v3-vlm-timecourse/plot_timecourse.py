"""Make slide-ready SVG charts from scored time-course summaries (stdlib only)."""

import argparse
import html
import json
from pathlib import Path

from timecourse_common import STAGES

COLORS = ("#2563eb", "#db2777", "#059669", "#d97706", "#7c3aed",
          "#0891b2", "#dc2626", "#65a30d", "#9333ea", "#475569")


def chart(path: Path, title: str, series: list[tuple[str, list[float], str]]) -> None:
    width, height = 960, 600
    left, top, right, bottom = 78, 76, 300, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    def x(stage: int) -> float:
        return left + plot_w * stage / 50
    def y(value: float) -> float:
        return top + plot_h * (1 - value)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="35" font-family="Arial" font-size="22" font-weight="bold">{html.escape(title)}</text>']
    for tick in (0, .2, .4, .6, .8, 1):
        parts += [f'<line x1="{left}" y1="{y(tick):.1f}" x2="{left+plot_w}" y2="{y(tick):.1f}" stroke="#e2e8f0"/>',
                  f'<text x="{left-12}" y="{y(tick)+5:.1f}" text-anchor="end" font-family="Arial" font-size="13" fill="#475569">{tick:.1f}</text>']
    for stage in STAGES:
        parts.append(f'<text x="{x(stage):.1f}" y="{top+plot_h+25}" text-anchor="middle" font-family="Arial" font-size="13" fill="#475569">{stage}%</text>')
    parts.append(f'<text x="{left+plot_w/2:.1f}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="14">Denoising progress</text>')
    for index, (label, values, color) in enumerate(series):
        points = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in zip(STAGES, values))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
        for stage, value in zip(STAGES, values):
            parts.append(f'<circle cx="{x(stage):.1f}" cy="{y(value):.1f}" r="4" fill="{color}"/>')
        ly = top + 15 + 28 * index
        parts.append(f'<line x1="{left+plot_w+22}" y1="{ly}" x2="{left+plot_w+48}" y2="{ly}" stroke="{color}" stroke-width="4"/>')
        parts.append(f'<text x="{left+plot_w+57}" y="{ly+5}" font-family="Arial" font-size="13">{html.escape(label)}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run_dir / "summary_all_stages.json").read_text())
    def values(grouping: str, group: str, metric: str) -> list[float]:
        by_stage = {r["stage"]: r[metric] for r in summary if r["grouping"] == grouping and r["group"] == group}
        if set(by_stage) != set(STAGES):
            raise ValueError(f"Missing stage for {grouping}/{group}")
        return [by_stage[stage] for stage in STAGES]
    chart(args.run_dir / "molmo_overall.svg", "Molmo2-4B: final image count and correctness",
          [("Exact final count", values("all", "all", "final_count_exact"), COLORS[0]),
           ("Correct / incorrect", values("all", "all", "correctness_accuracy"), COLORS[1])])
    classes = sorted({r["group"] for r in summary if r["grouping"] == "class"})
    chart(args.run_dir / "molmo_by_class.svg", "Molmo2-4B: exact final count by class",
          [(cls, values("class", cls, "final_count_exact"), COLORS[i]) for i, cls in enumerate(classes)])
    chart(args.run_dir / "molmo_correctness_by_class.svg", "Molmo2-4B: correctness accuracy by class",
          [(cls, values("class", cls, "correctness_accuracy"), COLORS[i]) for i, cls in enumerate(classes)])
    counts = sorted({r["group"] for r in summary if r["grouping"] == "requested_count"})
    chart(args.run_dir / "molmo_by_requested_count.svg", "Molmo2-4B: exact final count by requested count",
          [(f"Count {count}", values("requested_count", count, "final_count_exact"), COLORS[i]) for i, count in enumerate(counts)])
    chart(args.run_dir / "molmo_correctness_by_requested_count.svg", "Molmo2-4B: correctness accuracy by requested count",
          [(f"Count {count}", values("requested_count", count, "correctness_accuracy"), COLORS[i]) for i, count in enumerate(counts)])
    print(f"Wrote five SVG charts to {args.run_dir}")


if __name__ == "__main__":
    main()
