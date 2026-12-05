"""Evaluate the deployed single-view decision for each food, including identity errors and retakes."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_apple_orange, prepare_agrifresh
from scripts.evaluate_holdout import verify_files
from src.app_pipeline import run_multiview_pipeline
from src.classifier import APPLE_ORANGE_CHECKPOINT, MIXED_CHECKPOINT
from src.config import ROOT
from src.dataset_inspection import file_sha256, write_csv
from src.pipeline import load_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/mixed_produce")
    args = parser.parse_args()
    models = load_models(args.device)
    hashes = verify_files()
    for checkpoint, experiment in [(APPLE_ORANGE_CHECKPOINT, "produce"), (MIXED_CHECKPOINT, "mixed_produce")]:
        reference = json.loads((ROOT / "results" / experiment / "training.json").read_text())
        if file_sha256(checkpoint) != reference["checkpoint_sha256"]:
            raise ValueError(f"Use the frozen {experiment} checkpoint for this evaluation")
    bank = models[1]
    if (bank.apple_orange.manifest_sha256 != file_sha256(prepare_apple_orange.MANIFEST)
            or bank.mixed.manifest_sha256 != file_sha256(prepare_agrifresh.MANIFEST)
            or bank.banana.manifest_sha256 != hashes["manifest_sha256"]):
        raise ValueError("Model and split manifest fingerprints differ")
    rows = []
    with prepare_agrifresh.MANIFEST.open(newline="") as f:
        for record in csv.DictReader(f):
            if record["split"] != "test":
                continue
            path = ROOT / record["image_path"]
            if file_sha256(path) != record["sha256"]:
                raise ValueError(f"Unexpected test image: {path}")
            with path.open("rb") as stream:
                result = run_multiview_pipeline([stream], models=models)
            view = result["per_view"][0]
            if view["status"] == "processing_failed":
                raise RuntimeError(f"Inference failed on {path}; evaluation is incomplete")
            decision = result.get("assessment", {}).get("decision", "")
            fruit = record.get("produce_type") or "banana"
            if not decision:
                outcome = "retake"
            elif decision == "uncertain":
                outcome = "uncertain"
            elif view["produce_type"] != fruit:
                outcome = "wrong_fruit"
            elif decision != record["condition_label"]:
                outcome = "wrong_condition"
            else:
                outcome = "correct"
            rows.append(dict(source=record["source"], image_path=record["image_path"], sha256=record["sha256"], fruit=fruit,
                             source_label=record["condition_label"], capture_group=record["capture_group"],
                             status=view["status"], segmentation_method=view.get("segmentation_method", "YOLO mask") if view["status"] == "success" else "",
                             detected=view.get("detector_produce_type", view["produce_type"]),
                             predicted_fruit=view["produce_type"], decision=decision, outcome=outcome,
                             p_spoiled=(view["probs"] or {}).get("visible_spoilage", "")))
            if len(rows) % 100 == 0:
                print(f"Assessed {len(rows)} held-out photos", flush=True)
    summary = defaultdict(Counter)
    for row in rows:
        summary[row["fruit"]][row["outcome"]] += 1
        summary[row["fruit"]]["tested"] += 1
        if row["source_label"] == "visible_spoilage":
            summary[row["fruit"]]["source_spoiled"] += 1
            summary[row["fruit"]]["spoiled_called_fresh"] += int(row["decision"] == "apparently_fresh")
    write_csv(args.output / "predictions.csv", list(rows[0]), rows)
    (args.output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
