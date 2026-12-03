"""
PLACEHOLDER DATA GENERATOR — produces fake but structurally valid predictions so you
can verify evaluate_systems.py works mechanically before TM1's classifier is ready.
DO NOT use these numbers in the paper. Delete/replace this file's output once real
predictions exist.
"""
import csv
import random
from pathlib import Path

random.seed(42)  # reproducible placeholder data

MANIFEST = Path("data/manifests/multiview_manifest.csv")
OUT = Path("data/predictions/test_predictions.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)


def fake_probs(true_label: str) -> dict:
    """Biased-but-noisy fake probabilities so System B/C show plausible (not perfect) behavior."""
    if true_label == "apparently_fresh":
        p = min(max(random.gauss(0.75, 0.15), 0.0), 1.0)
    else:
        p = min(max(random.gauss(0.25, 0.15), 0.0), 1.0)
    return {"apparently_fresh": p, "visible_spoilage": 1 - p}


def main():
    rows = []
    with open(MANIFEST, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "test":
                continue
            probs = fake_probs(row["condition_label"])
            rows.append({
                "item_id": row["item_id"],
                "view_id": row["view_id"],
                "image_path": row["image_path"],
                "true_label": row["condition_label"],
                "p_apparently_fresh": probs["apparently_fresh"],
                "p_visible_spoilage": probs["visible_spoilage"],
            })

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} SYNTHETIC (placeholder) prediction rows to {OUT}")


if __name__ == "__main__":
    main()