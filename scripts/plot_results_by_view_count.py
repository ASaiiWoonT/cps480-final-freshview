"""
Reads results/day8/system_comparison.csv (written automatically by evaluate_systems.py's
export_csv() step — this file already exists from Day 8, no placeholder left).

Because System A is 1 view and Systems B/C are "2-3" views (small, mixed-size groups),
this plots a bar chart grouped by system rather than a line chart by exact view count,
which would be misleading given only 2 real multiview groups exist.
"""
import csv
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path("results/day8/system_comparison.csv")

def main():
    if not RESULTS.exists():
        print(f"Missing {RESULTS}. Run scripts/evaluate_systems.py first.")
        return

    rows = list(csv.DictReader(open(RESULTS, encoding="utf-8")))
    systems = [r["system"] for r in rows]
    accuracy = [float(r["accuracy"]) for r in rows]
    n_items = [r["n_items"] for r in rows]

    fig, ax = plt.subplots()
    bars = ax.bar(systems, accuracy, color=["#4C72B0", "#DD8452", "#55A868"])
    for bar, n in zip(bars, n_items):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"n={n}", ha="center", fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("System comparison (sample sizes shown — see Limitations)")
    plt.xticks(rotation=15)
    fig.tight_layout()
    Path("paper/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("paper/figures/accuracy_by_system.png", dpi=200)
    print("Saved paper/figures/accuracy_by_system.png")

if __name__ == "__main__":
    main()