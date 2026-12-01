"""Exercise the integrated vision pipeline on validation photos and TR-6 demonstrations."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classifier import DEFAULT_CHECKPOINT
from src.config import ROOT
from src.dataset_inspection import file_sha256
from src.images import read_image
from src.pipeline import analyze_image, load_models


def assess(row, detector, classifier):
    path = ROOT / row["image_path"]
    with path.open("rb") as stream:
        image = read_image(stream)
    result = analyze_image(image, detector=detector, classifier=classifier)
    scores = result["condition_probabilities"]
    if result["status"] == "success":
        assert result["produce_type"] == "banana", path
        assert 0 <= result["detection_confidence"] <= 1, path
        assert result["mask"].size == image.size, path
        assert result["mask"].getbbox() == result["crop_box"], path
        left, top, right, bottom = result["crop_box"]
        assert result["segmented_image"].size == (right - left, bottom - top), path
        assert list(scores) == classifier.labels, path
        assert all(0 <= p <= 1 for p in scores.values()) and isclose(sum(scores.values()), 1, abs_tol=1e-6), path
    else:
        assert result["status"] in {
            "no_produce_detected", "multiple_objects", "segmentation_failed", "unsupported_produce"
        }, (path, result["status"])
        assert scores is None and result["error"], path
    assert result["processing_time_ms"] >= 0, path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    reference = ROOT / "results/day6"
    reference_run = json.loads((reference / "validation.json").read_text())
    if not DEFAULT_CHECKPOINT.is_file():
        parser.error(f"Place the Day 6 checkpoint at {DEFAULT_CHECKPOINT}.")
    if file_sha256(DEFAULT_CHECKPOINT) != reference_run["checkpoint_sha256"]:
        parser.error("The local checkpoint differs from the Day 6 validation record.")
    detector, classifier = load_models(args.device, banana_baseline=True)
    counts = Counter()
    with (reference / "validation_predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            result = assess(row, detector, classifier)
            expected = row["detector_status"]
            if expected == "segmented":
                expected = "success"
                scores = result["condition_probabilities"]
                assert scores is not None, (row["image_path"], result["status"])
                assert max(scores, key=scores.get) == classifier.labels[int(row["original"])], row["image_path"]
            assert result["status"] == expected, (row["image_path"], result["status"], expected)
            counts[result["status"]] += 1
    assert sum(counts.values()) == reference_run["validation_total"] > 0
    print(f"Validation on {classifier.device}: {dict(counts)}", flush=True)

    sessions = defaultdict(list)
    with (ROOT / "data/manifests/day3_demo_views.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            result = assess(row, detector, classifier)
            sessions[row["session"]].append(result["status"])
    assert sessions and all(len(views) == 3 for views in sessions.values())
    view_counts = Counter(status for views in sessions.values() for status in views)
    session_counts = Counter(views.count("success") for views in sessions.values())
    print(f"TR-6 demo views: {dict(view_counts)}")
    print(f"Demo sessions by number of accepted views (out of 3): {dict(sorted(session_counts.items()))}")


if __name__ == "__main__":
    main()
