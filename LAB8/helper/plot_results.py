import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


RUN_DIR = Path("runs")
PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)


def parse_logs():
    runs = []
    for path in sorted(RUN_DIR.glob("results_[1-4].txt")):
        text = path.read_text(encoding="utf-8")
        sections = re.split(r"=== (.*?) ===", text)
        run = {"name": path.stem}
        for i in range(1, len(sections), 2):
            model_name = sections[i].replace(" MODEL TRAINING", "").lower()
            body = sections[i + 1]
            losses = [
                float(value)
                for value in re.findall(r"Epoch \d+/\d+ \| Loss: ([0-9.]+)", body)
            ]
            test_ce = float(re.search(r"Test: Cross entropy: ([0-9.]+)", body).group(1))
            run[model_name] = {"losses": losses, "test_ce": test_ce}
        runs.append(run)
    return runs


def polyline(points, color):
    values = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" '
        f'points="{values}" />'
    )


def write_loss_svg(runs):
    width, height = 820, 460
    left, right, top, bottom = 70, 30, 40, 70
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_epoch = max(len(run["classic"]["losses"]) for run in runs)
    all_values = [
        value
        for run in runs
        for model in ("classic", "attention")
        for value in run[model]["losses"]
    ]
    y_min, y_max = min(all_values) * 0.95, max(all_values) * 1.03

    def x(epoch):
        return left + (epoch - 1) / (max_epoch - 1) * plot_w

    def y(value):
        return top + (y_max - value) / (y_max - y_min) * plot_h

    classic_avg = []
    attention_avg = []
    for epoch in range(max_epoch):
        classic_avg.append(sum(run["classic"]["losses"][epoch] for run in runs) / len(runs))
        attention_avg.append(sum(run["attention"]["losses"][epoch] for run in runs) / len(runs))

    classic_points = [(x(i + 1), y(v)) for i, v in enumerate(classic_avg)]
    attention_points = [(x(i + 1), y(v)) for i, v in enumerate(attention_avg)]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="24" text-anchor="middle" font-family="Arial" font-size="18">Average training loss over four runs</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222"/>',
    ]

    for tick in range(1, max_epoch + 1):
        tx = x(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="{top + plot_h}" x2="{tx:.1f}" y2="{top + plot_h + 5}" stroke="#222"/>')
        parts.append(f'<text x="{tx:.1f}" y="{top + plot_h + 22}" text-anchor="middle" font-family="Arial" font-size="12">{tick}</text>')

    for value in (0.4, 0.8, 1.2, 1.6, 2.0):
        if y_min <= value <= y_max:
            ty = y(value)
            parts.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{left + plot_w}" y2="{ty:.1f}" stroke="#ddd"/>')
            parts.append(f'<text x="{left - 10}" y="{ty + 4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}</text>')

    parts.extend([
        polyline(classic_points, "#276fbf"),
        polyline(attention_points, "#c43b32"),
        f'<text x="{width / 2}" y="{height - 20}" text-anchor="middle" font-family="Arial" font-size="14">Epoch</text>',
        f'<text x="18" y="{height / 2}" text-anchor="middle" transform="rotate(-90 18 {height / 2})" font-family="Arial" font-size="14">Loss</text>',
        '<rect x="610" y="58" width="14" height="14" fill="#276fbf"/>',
        '<text x="632" y="70" font-family="Arial" font-size="13">classic</text>',
        '<rect x="610" y="82" width="14" height="14" fill="#c43b32"/>',
        '<text x="632" y="94" font-family="Arial" font-size="13">attention</text>',
        '</svg>',
    ])
    (PLOT_DIR / "training_loss.svg").write_text("\n".join(parts), encoding="utf-8")


def write_test_ce_svg(runs):
    width, height = 560, 420
    left, right, top, bottom = 70, 40, 45, 70
    plot_h = height - top - bottom
    classic_avg = sum(run["classic"]["test_ce"] for run in runs) / len(runs)
    attention_avg = sum(run["attention"]["test_ce"] for run in runs) / len(runs)
    max_value = max(classic_avg, attention_avg) * 1.12

    bars = [("classic", classic_avg, "#276fbf", 165), ("attention", attention_avg, "#c43b32", 335)]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="26" text-anchor="middle" font-family="Arial" font-size="18">Average test cross entropy over four runs</text>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222"/>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" stroke="#222"/>',
    ]

    for label, value, color, cx in bars:
        bar_h = value / max_value * plot_h
        y = top + plot_h - bar_h
        parts.append(f'<rect x="{cx - 45}" y="{y:.1f}" width="90" height="{bar_h:.1f}" fill="{color}"/>')
        parts.append(f'<text x="{cx}" y="{y - 8:.1f}" text-anchor="middle" font-family="Arial" font-size="13">{value:.4f}</text>')
        parts.append(f'<text x="{cx}" y="{top + plot_h + 24}" text-anchor="middle" font-family="Arial" font-size="13">{label}</text>')

    for value in (0.2, 0.4, 0.6, 0.8):
        if value <= max_value:
            y = top + plot_h - value / max_value * plot_h
            parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#ddd"/>')
            parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.1f}</text>')

    parts.extend([
        f'<text x="18" y="{height / 2}" text-anchor="middle" transform="rotate(-90 18 {height / 2})" font-family="Arial" font-size="14">Cross entropy</text>',
        '</svg>',
    ])
    (PLOT_DIR / "test_cross_entropy.svg").write_text("\n".join(parts), encoding="utf-8")


def write_summary_table(runs):
    lines = [
        "run,classic_final_loss,classic_test_ce,attention_final_loss,attention_test_ce",
    ]
    for run in runs:
        lines.append(
            f'{run["name"]},{run["classic"]["losses"][-1]:.4f},{run["classic"]["test_ce"]:.4f},'
            f'{run["attention"]["losses"][-1]:.4f},{run["attention"]["test_ce"]:.4f}'
        )
    (RUN_DIR / "summary.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    runs = parse_logs()
    if not runs:
        raise SystemExit("No run logs found in runs/results_*.txt")
    write_loss_svg(runs)
    write_test_ce_svg(runs)
    write_summary_table(runs)
    print("Wrote plots/training_loss.svg")
    print("Wrote plots/test_cross_entropy.svg")
    print("Wrote runs/summary.csv")


if __name__ == "__main__":
    main()
