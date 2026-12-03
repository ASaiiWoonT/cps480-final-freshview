"""
Compares System A (single view), System B (multiview fusion), System C (multiview +
uncertainty) using TM1's REAL test predictions.

Input: results/day8/predictions.csv  (confirmed real columns, not guessed):
  split, image_path, sha256, capture_group, condition_label, target, width, height,
  classifier_prediction, classifier_p_fresh, classifier_p_spoiled,
  pipeline_status, detected_produce, detection_confidence, error,
  pipeline_prediction, pipeline_p_fresh, pipeline_p_spoiled, resolution_prediction,
  classifier_ms, pipeline_ms

We use pipeline_p_fresh / pipeline_p_spoiled (the full detect+segment+classify pipeline
output), not classifier_p_fresh/spoiled (classifier run on the raw uncropped image),
because the deployed Streamlit app also runs the full pipeline, not the bare classifier.

condition_label is the ground truth string ("apparently_fresh" / "visible_spoilage").
capture_group identifies which images came from the same physical photo session --
this is the closest thing to a multiview grouping key TM1's data provides.

IMPORTANT, CONFIRMED FINDING (not a placeholder, a real result to report):
Only 2 of the capture_groups in this file contain more than one image (sizes 5 and 10).
This means genuine same-item multiview evaluation (Systems B/C) can only be run on
those 2 groups. Report this sample size explicitly in the paper per the project's
Buffer section D: "If only a small valid multiview dataset exists ... report the
small sample size and avoid strong generalization claims." System A's result below,
by contrast, uses the FULL single-view test set and is a solid, reportable number.
"""

# CALIBRATED from results/day6/validation_predictions.csv via scripts/calibrate_thresholds.py
# (27 validation rows, 18 spoiled / 9 fresh -- 100% coverage at 100% accuracy among covered items)
MAX_PROB_THRESHOLD = 0.5         # calibrated -- see scripts/calibrate_thresholds.py output
DISAGREEMENT_THRESHOLD = 0.3     # heuristic -- no multiview validation data exists to calibrate this properly

import csv
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.multiview import ViewPrediction, fuse_predictions
from src.uncertainty import assess

PREDICTIONS_CSV = Path("results/day8/predictions.csv")
MIN_VIEWS_FOR_MULTIVIEW = 2


def load_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def accuracy_and_macro_f1(y_true, y_pred):
    labels = ["apparently_fresh", "visible_spoilage"]
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if y_true else 0.0
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
    return {"accuracy": accuracy, "macro_f1": sum(f1s) / len(f1s)}


def spoiled_as_fresh_rate(y_true, y_pred):
    spoiled_total = sum(1 for t in y_true if t == "visible_spoilage")
    spoiled_missed = sum(1 for t, p in zip(y_true, y_pred) if t == "visible_spoilage" and p == "apparently_fresh")
    return spoiled_missed / spoiled_total if spoiled_total else 0.0


def predicted_label(probs):
    return "apparently_fresh" if probs["apparently_fresh"] >= probs["visible_spoilage"] else "visible_spoilage"


def run_system_a(rows):
    """Single-view baseline: every successfully-processed row in the test split, taken
    independently (one photo = one prediction), using the real pipeline output."""
    y_true, y_pred = [], []
    skipped = 0
    for row in rows:
        if row["pipeline_status"] != "success":
            skipped += 1
            continue
        y_true.append(row["condition_label"])
        probs = {
            "apparently_fresh": float(row["pipeline_p_fresh"]),
            "visible_spoilage": float(row["pipeline_p_spoiled"]),
        }
        y_pred.append(predicted_label(probs))
    metrics = accuracy_and_macro_f1(y_true, y_pred)
    metrics["spoiled_as_fresh_rate"] = spoiled_as_fresh_rate(y_true, y_pred)
    metrics["n_items"] = len(y_true)
    metrics["n_skipped_failed_pipeline"] = skipped
    return metrics


def group_by_capture(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["pipeline_status"] != "success":
            continue
        groups[row["capture_group"]].append(row)
    return groups


def run_multiview(rows, use_uncertainty: bool):
    groups = group_by_capture(rows)
    multi_groups = {g: r for g, r in groups.items() if len(r) >= MIN_VIEWS_FOR_MULTIVIEW}

    y_true, y_pred = [], []
    abstained = 0
    for group_id, members in multi_groups.items():
        true_label = members[0]["condition_label"]
        views = [
            ViewPrediction(
                view_id=str(i),
                probs={
                    "apparently_fresh": float(m["pipeline_p_fresh"]),
                    "visible_spoilage": float(m["pipeline_p_spoiled"]),
                },
            )
            for i, m in enumerate(members)
        ]
        fused = fuse_predictions(views)

        if use_uncertainty:
            decision = assess(fused["fused"], fused["per_view"], MAX_PROB_THRESHOLD, DISAGREEMENT_THRESHOLD)
            if decision["decision"] == "uncertain":
                abstained += 1
                continue
            pred_label = decision["decision"]
        else:
            pred_label = predicted_label(fused["fused"])

        y_true.append(true_label)
        y_pred.append(pred_label)

    metrics = accuracy_and_macro_f1(y_true, y_pred) if y_true else {"accuracy": None, "macro_f1": None}
    metrics["spoiled_as_fresh_rate"] = spoiled_as_fresh_rate(y_true, y_pred) if y_true else None
    metrics["n_groups_total"] = len(multi_groups)
    metrics["n_answered"] = len(y_true)
    metrics["n_abstained"] = abstained
    metrics["coverage"] = len(y_true) / len(multi_groups) if multi_groups else None
    metrics["SAMPLE_SIZE_WARNING"] = (
        f"Only {len(multi_groups)} genuine multiview capture groups exist in this dataset. "
        "Treat this as a feasibility demonstration, not a generalizable result."
    )
    return metrics


RESULTS_OUT = Path("results/day8/system_comparison.csv")


def export_csv(a, b, c):
    """Write a flat CSV for plot_results_by_view_count.py and for the paper's results table."""
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"system": "A_single_view", "n_views": 1, "accuracy": a["accuracy"], "macro_f1": a["macro_f1"],
         "spoiled_as_fresh_rate": a["spoiled_as_fresh_rate"], "n_items": a["n_items"], "coverage": 1.0},
        {"system": "B_multiview_fusion", "n_views": "2-3", "accuracy": b["accuracy"], "macro_f1": b["macro_f1"],
         "spoiled_as_fresh_rate": b["spoiled_as_fresh_rate"], "n_items": b["n_answered"], "coverage": b["coverage"]},
        {"system": "C_multiview_uncertainty", "n_views": "2-3", "accuracy": c["accuracy"], "macro_f1": c["macro_f1"],
         "spoiled_as_fresh_rate": c["spoiled_as_fresh_rate"], "n_items": c["n_answered"], "coverage": c["coverage"]},
    ]
    with open(RESULTS_OUT, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote comparison table to {RESULTS_OUT}")


def main():
    if not PREDICTIONS_CSV.exists():
        print(f"ERROR: {PREDICTIONS_CSV} not found. Pull TM1's latest branch first.")
        return
    rows = load_rows(PREDICTIONS_CSV)
    test_rows = [r for r in rows if r["split"] == "test"]
    print(f"Loaded {len(rows)} total rows, {len(test_rows)} in the test split.\n")

    print("=== System A: single-view baseline (full test set) ===")
    a = run_system_a(test_rows)
    for k, v in a.items():
        print(f"  {k}: {v}")

    print("\n=== System B: multiview fusion, no uncertainty (small sample) ===")
    b = run_multiview(test_rows, use_uncertainty=False)
    for k, v in b.items():
        print(f"  {k}: {v}")

    print("\n=== System C: multiview fusion + uncertainty abstention (small sample) ===")
    c = run_multiview(test_rows, use_uncertainty=True)
    for k, v in c.items():
        print(f"  {k}: {v}")

    export_csv(a, b, c)


if __name__ == "__main__":
    main()