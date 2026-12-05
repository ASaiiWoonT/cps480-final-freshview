"""Render the outcomes of each decision policy on the same set of TR-6 captures."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matplotlib.figure import Figure
from src.config import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/multiview/system_comparison.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "paper/figures/session_outcomes.pdf")
    args = parser.parse_args()
    with args.input.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        parser.error("The comparison table is empty")
    fig = Figure(figsize=(5.2, 2.3), layout="constrained")
    ax = fig.subplots()
    labels = [f"{r['system']} · {r['views']} view" + ("s" if r["views"] != "1" else "") for r in rows]
    starts = [0] * len(rows)
    for key, color in (("correct", "#286354"), ("wrong", "#a64632"), ("uncertain", "#eed294"), ("retake", "#ccd5da")):
        counts = [int(r[key]) for r in rows]
        bars = ax.barh(labels, counts, left=starts, color=color, height=0.72, label=key.capitalize())
        ax.bar_label(bars, labels=[str(n) if n else "" for n in counts], label_type="center",
                     color="white" if key in {"correct", "wrong"} else "black", fontsize=9)
        starts = [left + width for left, width in zip(starts, counts)]
    ax.invert_yaxis()
    ax.set_xlim(0, max(starts))
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1), ncol=4, frameon=False,
              handlelength=1, columnspacing=1, fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
