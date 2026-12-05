"""Compare first-view, mean fusion and selective fusion on the same TR-6 sessions."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
from src.dataset_inspection import write_csv

CONDITIONS = {"Not_spoiled": "apparently_fresh", "Spoiled": "visible_spoilage"}
POLICIES = (
    ("A", 1, "mean_label"),
    ("B", 2, "mean_label"),
    ("C", 2, "uncertainty_decision"),
    ("B", 3, "mean_label"),
    ("C", 3, "uncertainty_decision"),
)


def summarize(rows):
    """Use each eligible session once per policy, retaining every failure in its denominator."""
    sessions = defaultdict(dict)
    for row in rows:
        session, n = row["session"], int(row["n_views"])
        if n in sessions[session] or n not in (1, 2, 3):
            raise ValueError(f"Invalid or duplicate view count for {session}")
        sessions[session][n] = row
    if not sessions:
        raise ValueError("No TR-6 session results found")
    for session, group in sessions.items():
        if set(group) != {1, 2, 3} or len({r["source_label"] for r in group.values()}) != 1:
            raise ValueError(f"Incomplete session or inconsistent source label for {session}")

    output = []
    for system, n, field in POLICIES:
        correct = wrong = uncertain = retake = false_fresh = 0
        for group in sessions.values():
            row = group[n]
            truth = CONDITIONS[row["source_label"]]
            if row["status"] == "error":
                retake += 1
                continue
            if row["status"] != "ok" or row[field] not in {*CONDITIONS.values(), "uncertain"}:
                raise ValueError(f"Invalid decision for {row['session']}")
            decision = row[field]
            if decision == "uncertain":
                uncertain += 1
            elif decision == truth:
                correct += 1
            else:
                wrong += 1
                false_fresh += int(truth == "visible_spoilage")
        answered = correct + wrong
        output.append(dict(system=system, views=n, sessions=len(sessions), correct=correct, wrong=wrong,
                           uncertain=uncertain, retake=retake, spoiled_called_fresh=false_fresh,
                           coverage=answered / len(sessions),
                           accuracy_answered=correct / answered if answered else ""))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/day10/demo_sessions.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/multiview/system_comparison.csv")
    args = parser.parse_args()
    with args.input.open(newline="") as handle:
        rows = summarize(csv.DictReader(handle))
    write_csv(args.output, list(rows[0]), rows)
    print(f"Wrote {len(rows)} policy comparisons for {rows[0]['sessions']} demonstration sessions.")


if __name__ == "__main__":
    main()
