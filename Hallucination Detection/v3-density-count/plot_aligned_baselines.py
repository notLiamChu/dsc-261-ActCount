"""Plot exact final-image count for three baselines on aligned test IDs."""

import argparse
import csv
import html
from pathlib import Path

MODELS = (("human-heatmap", "Human heatmap count", "#e8a946"),
          ("target-only", "Target only", "#94a3b8"),
          ("direct-cnn", "Direct CNN", "#5b8def"))


def plot(path: Path, metrics: dict, title: str) -> None:
    n = next(iter(metrics.values()))["n"]
    if any(m["n"] != n for m in metrics.values()):
        raise ValueError("Methods have different denominators")
    width, height = 1100, 530
    left, right = 310, 920
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="#0a111c"/>',
             f'<text x="55" y="68" font-family="Arial" font-size="31" font-weight="bold" fill="white">{html.escape(title)}</text>',
             f'<text x="55" y="101" font-family="Arial" font-size="17" fill="#afbed0">Same {n} test IDs for all methods · 20% heatmap</text>']
    for tick in (0, .25, .5, .75, 1):
        x = left + (right - left) * tick
        parts.append(f'<line x1="{x:.1f}" y1="145" x2="{x:.1f}" y2="425" stroke="#314254"/>')
        parts.append(f'<text x="{x:.1f}" y="463" text-anchor="middle" font-family="Arial" font-size="15" fill="#afbed0">{tick:.0%}</text>')
    for index, (key, label, color) in enumerate(MODELS):
        metric = metrics[key]
        y = 170 + index * 95
        rate = metric["exact_final_count_n"] / n
        parts.append(f'<text x="55" y="{y+27}" font-family="Arial" font-size="20" fill="white">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{right-left}" height="36" rx="5" fill="#203144"/>')
        parts.append(f'<rect x="{left}" y="{y}" width="{(right-left)*rate:.1f}" height="36" rx="5" fill="{color}"/>')
        parts.append(f'<text x="950" y="{y+18}" font-family="Arial" font-size="19" font-weight="bold" fill="white">{rate:.1%}</text>')
        parts.append(f'<text x="950" y="{y+39}" font-family="Arial" font-size="13" fill="#afbed0">{metric["exact_final_count_n"]}/{n}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    with (args.run_dir / "metrics_all_folds.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for fold, label in (("0", "Fold 0"), ("all", "All five folds")):
        metrics = {r["model"]: {"n": int(r["n"]), "exact_final_count_n": int(r["exact_final_count_n"])}
                   for r in rows if r["fold"] == fold}
        if set(metrics) != {m[0] for m in MODELS}:
            raise ValueError(f"Missing model for {fold}")
        path = args.run_dir / f"exact_final_count_{fold}.svg"
        plot(path, metrics, f"Exact final-image count · {label}")
        print(path)


if __name__ == "__main__":
    main()
