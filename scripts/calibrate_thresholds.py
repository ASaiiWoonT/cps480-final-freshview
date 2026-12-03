"""
Calibrate MAX_PROB_THRESHOLD and DISAGREEMENT_THRESHOLD using REAL validation data.

Input: results/day6/validation_predictions.csv (TM1's real validation output)
Real columns confirmed from the file itself:
  image_path, capture_group, target, original, original_spoilage_probability,
  detector_status, crop, crop_spoilage_probability, mask_fraction, cool_background,
  darker, brighter, resolution_only, classifier_ms

target: 0 = apparently_fresh, 1 = visible_spoilage (confirmed against results/day8/predictions.csv,
        where target=0 lines up with condition_label=apparently_fresh)

We use crop_spoilage_probability as "P(visible_spoilage)" since it reflects the
post-segmentation score the real pipeline will emit in production, not the raw
unsegmented original image.

This file has no multiview grouping worth using (validation set, not test set) --
it is ONLY for picking a max-probability confidence cutoff. Disagreement threshold
cannot be calibrated from single-image validation data (there's nothing to disagree
with), so it is set via a documented heuristic below, not invented arbitrarily.

# PLACEHOLDER: DISAGREEMENT_THRESHOLD_HEURISTIC
# No validation data contains multiple views of the same item, so this threshold
# cannot be calibrated the same way. Set to 0.30 as a documented, conservative
# starting point (clearly label this in the paper as a heuristic, not validation-derived).
# If TM1 or you later obtain multi-view validation items, recalibrate properly.
"""
import csv
from pathlib import Path

VALIDATION_CSV = Path("results/day6/validation_predictions.csv")
DISAGREEMENT_THRESHOLD_HEURISTIC = 0.30  # PLACEHOLDER — see note above


def load_validation(path: Path):
    y_true, p_spoiled = [], []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["crop_spoilage_probability"] in (None, ""):
                continue  # skip rows where segmentation/crop failed
            y_true.append(int(row["target"]))
            p_spoiled.append(float(row["crop_spoilage_probability"]))
    return y_true, p_spoiled


def best_max_prob_threshold(y_true, p_spoiled):
    """
    Sweep candidate thresholds on max(P(fresh), P(spoiled)). A prediction only
    "counts" (is not abstained) if its top-class probability clears the threshold.
    We pick the threshold that maximizes accuracy among non-abstained predictions,
    subject to covering at least 70% of validation items (coverage floor prevents
    picking a threshold so high it abstains on nearly everything).
    """
    candidates = [round(0.50 + 0.02 * i, 2) for i in range(26)]  # 0.50 .. 1.00
    best = None
    for t in candidates:
        covered_true, covered_pred = [], []
        for true_label, p_spoil in zip(y_true, p_spoiled):
            p_fresh = 1 - p_spoil
            max_prob = max(p_fresh, p_spoil)
            if max_prob < t:
                continue  # would abstain at this threshold
            pred_label = 1 if p_spoil >= p_fresh else 0
            covered_true.append(true_label)
            covered_pred.append(pred_label)
        coverage = len(covered_true) / len(y_true) if y_true else 0
        if coverage < 0.70 or not covered_true:
            continue
        accuracy = sum(1 for t_, p_ in zip(covered_true, covered_pred) if t_ == p_) / len(covered_true)
        candidate_result = {"threshold": t, "coverage": coverage, "accuracy": accuracy}
        if best is None or accuracy > best["accuracy"]:
            best = candidate_result
    return best


def main():
    if not VALIDATION_CSV.exists():
        print(f"ERROR: {VALIDATION_CSV} not found. Pull TM1's latest branch first.")
        return
    y_true, p_spoiled = load_validation(VALIDATION_CSV)
    print(f"Loaded {len(y_true)} validation rows with a valid crop_spoilage_probability.")
    print(f"Label balance: {sum(y_true)} spoiled / {len(y_true) - sum(y_true)} fresh")

    result = best_max_prob_threshold(y_true, p_spoiled)
    if result is None:
        print("Could not find a threshold meeting the 70% coverage floor. Review the data.")
        return

    print("\n--- Suggested thresholds (paste these into evaluate_systems.py) ---")
    print(f"MAX_PROB_THRESHOLD = {result['threshold']}")
    print(f"  -> covers {result['coverage']:.1%} of validation items at {result['accuracy']:.1%} accuracy among covered items")
    print(f"DISAGREEMENT_THRESHOLD = {DISAGREEMENT_THRESHOLD_HEURISTIC}  (heuristic -- no multiview validation data exists to calibrate this properly)")


if __name__ == "__main__":
    main()