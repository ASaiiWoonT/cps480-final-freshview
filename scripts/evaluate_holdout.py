"""Evaluate the frozen Day 6 single-view baseline on the Day 3 test partition."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from sklearn.tree import DecisionTreeClassifier

from scripts.evaluate import metrics
from scripts.plot_holdout import save_figures
from scripts.train import MANIFEST, split_rows
from src.classifier import DEFAULT_CHECKPOINT
from src.config import ROOT, load_config
from src.dataset_inspection import file_sha256, write_csv
from src.images import read_image
from src.pipeline import analyze_image, load_models


def verify_files():
    reference = json.loads((ROOT / "results/day6/validation.json").read_text())
    manifest_hash = file_sha256(MANIFEST)
    classifier_hash = file_sha256(DEFAULT_CHECKPOINT)
    if manifest_hash != reference["manifest_sha256"] or classifier_hash != reference["checkpoint_sha256"]:
        raise ValueError("Use the Day 3 split manifest and the selected Day 6 checkpoint.")
    identification = load_config()["identification"]
    detector_hash = file_sha256(ROOT / identification["model"])
    if detector_hash != "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152":
        raise ValueError("Detector weights differ from the Day 7 model used for the baseline.")
    if identification["confidence_threshold"] != 0.25:
        raise ValueError("The frozen detector uses a confidence threshold of 0.25.")
    classes = load_config("classes")
    if ("banana" not in classes["supported_produce"]
            or set(classes["recognition_candidates"]) != {"apple", "banana", "orange", "broccoli", "carrot"}):
        raise ValueError("Use the Day 7 produce categories for the frozen single-view baseline.")
    return {"manifest_sha256": manifest_hash, "classifier_sha256": classifier_hash, "detector_sha256": detector_hash}


def evaluate_photo(row, detector, classifier, resolution):
    path = ROOT / row["image_path"]
    if file_sha256(path) != row["sha256"]:
        raise ValueError(f"Test photo differs from the reviewed manifest: {path}")
    with path.open("rb") as stream:
        image = read_image(stream)
    start = perf_counter()
    scores = classifier.predict(image)
    classifier_ms = (perf_counter() - start) * 1000
    # The deployed pipeline makes its own condition prediction after detection.
    result = analyze_image(image, detector=detector, classifier=classifier)
    accepted = result["status"] == "success"
    pipeline_scores = result["condition_probabilities"]
    if accepted != (pipeline_scores is not None):
        raise ValueError(f"Inconsistent pipeline result for {path}")
    labels = classifier.labels
    return {
        "split": row["split"], "image_path": row["image_path"], "sha256": row["sha256"],
        "capture_group": row["capture_group"], "condition_label": row["condition_label"],
        "target": int(row["class_id"]), "width": image.width, "height": image.height,
        "classifier_prediction": labels.index(max(scores, key=scores.get)),
        "classifier_p_fresh": scores[labels[0]], "classifier_p_spoiled": scores[labels[1]],
        "pipeline_status": result["status"], "detected_produce": result["produce_type"],
        "detection_confidence": result["detection_confidence"], "error": result["error"],
        "pipeline_prediction": labels.index(max(pipeline_scores, key=pipeline_scores.get)) if accepted else "",
        "pipeline_p_fresh": pipeline_scores[labels[0]] if accepted else "",
        "pipeline_p_spoiled": pipeline_scores[labels[1]] if accepted else "",
        "resolution_prediction": int(resolution.predict([[image.width * image.height]])[0]),
        "classifier_ms": round(classifier_ms, 3), "pipeline_ms": result["processing_time_ms"],
    }


def summarize(records, labels):
    if not records:
        raise ValueError("The test partition is empty.")
    accepted = [r for r in records if r["pipeline_status"] == "success"]
    correct = sum(r["pipeline_prediction"] == r["target"] for r in accepted)
    by_class = {}
    for index, label in enumerate(labels):
        group = [r for r in records if r["target"] == index]
        by_class[label] = {
            "n": len(group),
            "classifier_wrong": sum(r["classifier_prediction"] != index for r in group),
            "pipeline_correct": sum(r["pipeline_prediction"] == index for r in group),
            "pipeline_wrong": sum(r["pipeline_prediction"] not in ("", index) for r in group),
            "statuses": dict(Counter(r["pipeline_status"] for r in group)),
            "capture_groups": dict(Counter(r["capture_group"] for r in group)),
        }
    timing = {}
    for field in ("classifier_ms", "pipeline_ms"):
        values = [r[field] for r in records]
        timing[field] = {"median": float(np.median(values)), "p95": float(np.percentile(values, 95))}
    spoiled = [row for row in records if row["target"] == 1]
    return {
        "n": len(records), "labels": labels,
        "classifier_all": metrics(records, "classifier_prediction"),
        "pipeline_returned": metrics(accepted, "pipeline_prediction"),
        "pipeline_coverage": len(accepted) / len(records),
        "pipeline_correct_returned": correct, "pipeline_correct_fraction_all": correct / len(records),
        "resolution_only": metrics(records, "resolution_prediction"),
        "spoiled_as_fresh": {
            "spoiled_photos": len(spoiled),
            "classifier_false_fresh": sum(row["classifier_prediction"] == 0 for row in spoiled),
            "pipeline_false_fresh": sum(row["pipeline_prediction"] == 0 for row in spoiled),
            "pipeline_declined_spoiled": sum(row["pipeline_prediction"] == "" for row in spoiled),
        },
        "by_class": by_class, "timing_ms": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results/day8")
    args = parser.parse_args()
    hashes = verify_files()
    rows = split_rows()  # Validates photo and capture-group separation across all three partitions.
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    resolution = DecisionTreeClassifier(max_depth=1, random_state=42)
    with (ROOT / "data/manifests/banana_inventory.csv").open(newline="") as handle:
        pixels = {r["sha256"]: int(r["width"]) * int(r["height"]) for r in csv.DictReader(handle)
                  if r["source"] == "mendeley_banana" and r["valid_image"].lower() == "true"}
    resolution.fit([[pixels[r["sha256"]]] for r in train], [int(r["class_id"]) for r in train])
    detector, classifier = load_models(args.device, banana_baseline=True)
    if classifier.manifest_sha256 != hashes["manifest_sha256"]:
        raise ValueError("Checkpoint was trained with another manifest.")
    warmup = Image.new("RGB", (640, 640))
    classifier.predict(warmup)
    detector.analyze(warmup)
    records = [evaluate_photo(row, detector, classifier, resolution) for row in test]
    summary = summarize(records, classifier.labels)
    summary.update(split="test", device=classifier.device, **hashes, preprocessing=classifier.settings,
                   detector=load_config()["identification"], resolution_area_cutoff=float(resolution.tree_.threshold[0]))
    args.output.mkdir(exist_ok=True, parents=True)
    save_figures(summary, args.output)
    write_csv(args.output / "predictions.csv", list(records[0]), records)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
