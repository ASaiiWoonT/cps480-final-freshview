"""Evaluate the frozen single-view classifier on the Day 3 validation partition."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from scripts.train import MANIFEST, REPORT, split_rows
from src.classifier import ConditionClassifier, DEFAULT_CHECKPOINT
from src.config import ROOT
from src.dataset_inspection import file_sha256, write_csv
from src.identification import ProduceDetector
from src.images import read_image
from src.pipeline import analyze_image


def metrics(rows, prediction):
    """Score only rows with predictions, returning the scored denominator."""
    scored = [r for r in rows if r[prediction] != ""]
    if not scored:
        return {"n": 0}
    truth = [r["target"] for r in scored]
    predicted = [r[prediction] for r in scored]
    return {
        "n": len(scored),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=[0, 1], average="macro", zero_division=0)),
        "recall_by_class": recall_score(truth, predicted, labels=[0, 1], average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
    }


def area(row):
    with Image.open(ROOT / row["image_path"]) as img:
        return [img.width * img.height]


def score_image(classifier, image):
    probabilities = classifier.predict(image)
    label = max(probabilities, key=probabilities.get)
    return classifier.labels.index(label), probabilities["visible_spoilage"]


def evaluate_photo(row, classifier, detector, resolution):
    with Image.open(ROOT / row["image_path"]) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    start = perf_counter()
    prediction, score = score_image(classifier, image)
    # predict() returns CPU probabilities, so GPU computation has finished here.
    elapsed_ms = (perf_counter() - start) * 1000
    detection = detector.analyze(image)
    brightness = ImageEnhance.Brightness(image)
    darker, _ = score_image(classifier, brightness.enhance(0.65))
    brighter, _ = score_image(classifier, brightness.enhance(1.35))
    record = {
        "image_path": row["image_path"], "capture_group": row["capture_group"],
        "target": int(row["class_id"]), "original": prediction, "original_spoilage_probability": score,
        "detector_status": detection["status"], "crop": "", "crop_spoilage_probability": "",
        "mask_fraction": "", "cool_background": "", "darker": darker, "brighter": brighter,
        "resolution_only": int(resolution.predict([[image.width * image.height]])[0]),
        "classifier_ms": round(elapsed_ms, 3),
    }
    if detection["status"] == "segmented":
        record["crop"], record["crop_spoilage_probability"] = score_image(classifier, detection["segmented_image"])
        mask = detection["mask"]
        record["mask_fraction"] = np.count_nonzero(np.asarray(mask)) / (image.width * image.height)
        background = Image.new("RGB", image.size, (64, 112, 160))
        recolored = Image.composite(image, background, mask)
        record["cool_background"], _ = score_image(classifier, recolored)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--image", type=Path, help="Assess one JPEG/PNG instead of evaluating the validation split")
    args = parser.parse_args()
    classifier = ConditionClassifier(device=args.device)
    detector = ProduceDetector(args.device)
    if args.image is not None:
        try:
            with args.image.open("rb") as handle:
                image = read_image(handle)
        except (ValueError, OSError) as error:
            parser.error(str(error))
        result = analyze_image(image, detector=detector, classifier=classifier)
        keys = ("status", "produce_type", "condition_probabilities", "error", "processing_time_ms")
        print(json.dumps({key: result[key] for key in keys}, indent=2))
        return
    manifest_digest = file_sha256(MANIFEST)
    if manifest_digest != classifier.manifest_sha256:
        raise ValueError("Checkpoint belongs to a different split manifest")
    rows = split_rows()
    train = [r for r in rows if r["split"] == "train"]
    resolution = DecisionTreeClassifier(max_depth=1, random_state=42)
    resolution.fit([area(r) for r in train], [int(r["class_id"]) for r in train])

    classifier.predict(Image.new("RGB", (224, 224)))
    records = [evaluate_photo(r, classifier, detector, resolution) for r in rows if r["split"] == "validation"]
    accepted = [r for r in records if r["detector_status"] == "segmented"]
    times = [r["classifier_ms"] for r in records]
    summary = {
        "split": "validation", "labels": classifier.labels,
        "checkpoint_sha256": file_sha256(DEFAULT_CHECKPOINT),
        "manifest_sha256": manifest_digest,
        "original_all": metrics(records, "original"), "original_paired": metrics(accepted, "original"),
        "crop_paired": metrics(accepted, "crop"), "resolution_only": metrics(records, "resolution_only"),
        "darker": metrics(records, "darker"), "brighter": metrics(records, "brighter"),
        "cool_background_paired": metrics(accepted, "cool_background"),
        "classifier_time_ms": {"device": classifier.device, "n": len(times),
                               "median": float(np.median(times)), "p95": float(np.percentile(times, 95))},
        "detector_outcomes": {
            name: dict(Counter(r["detector_status"] for r in records if r["target"] == index))
            for index, name in enumerate(classifier.labels)
        },
        "correct_original_after_detection": sum(r["target"] == r["original"] for r in accepted),
        "validation_total": len(records),
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT / "validation_predictions.csv", list(records[0]), records)
    (REPORT / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
