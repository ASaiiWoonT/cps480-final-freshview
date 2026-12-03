"""Prepare grouped apple/orange splits and the single-item masked crops used for training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageOps
from scripts.prepare_dataset import assign_groups
from src.classifier import APPLE_ORANGE_LABELS
from src.config import ROOT, load_config
from src.dataset_inspection import difference_hash, file_sha256, write_csv
from src.identification import ProduceDetector
from src.images import read_image

MANIFEST = ROOT / "data/manifests/apple_orange_splits.csv"
REPORT = ROOT / "results/produce"
CROPS = ROOT / "data/processed/apple_orange"


def inventory():
    receipt = json.loads((ROOT / "data/manifests/downloads/mendeley_apple_orange.json").read_text())
    rows = []
    for record in receipt["files"]:
        path = ROOT / record["image_path"]
        if file_sha256(path) != record["sha256"]:
            raise ValueError(f"Fingerprint mismatch: {path}")
        folder = path.parent.name
        fruit = "apple" if folder.endswith("Apple") else "orange"
        label = "apparently_fresh" if folder.startswith("Fresh") else "visible_spoilage"
        with Image.open(path) as photo:
            exif = photo.getexif()
            timestamp = exif.get_ifd(34665).get(36867) or exif.get(306) or ""
            photo.draft("RGB", (512, 512))
            dhash = difference_hash(ImageOps.exif_transpose(photo))
        rows.append(dict(image_path=record["image_path"], sha256=record["sha256"], dhash=dhash,
                         produce_type=fruit, condition_label=label, class_id=APPLE_ORANGE_LABELS.index(f"{fruit}/{label}"),
                         capture_group=timestamp[:10], split="", detector_status="", detector_type="", processed_path=""))
    return rows


def partition(rows):
    # All foods captured on one calendar day stay together. Optimize class balance using counts alone.
    dated = [r for r in rows if r["capture_group"]]
    cfg = load_config()
    groups = assign_groups([{**r, "condition_label": str(r["class_id"])} for r in dated],
                           cfg["dataset"], cfg["seed"])
    seen = set()
    for row in rows:
        row["split"] = groups.get(row["capture_group"], "missing_date")
        if row["sha256"] in seen:
            row["split"] = "duplicate"
        seen.add(row["sha256"])
    # Exclude both endpoints of close perceptual matches across calendar-day splits.
    eligible = [r for r in rows if r["split"] in {"train", "validation", "test"}]
    matches = set()
    for i, a in enumerate(eligible):
        for b in eligible[i + 1:]:
            if a["split"] != b["split"] and (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= 4:
                matches.update([a["sha256"], b["sha256"]])
    for row in eligible:
        if row["sha256"] in matches:
            row["split"] = "near_duplicate"
    # Fix a portable, stratified test sample before running the detector.
    rng = random.Random(cfg["seed"])
    for cls in range(len(APPLE_ORANGE_LABELS)):
        pool = [r for r in rows if r["split"] == "test" and r["class_id"] == cls]
        rng.shuffle(pool)
        for row in pool[12:]:
            row["split"] = "held_out_unused"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    rows = inventory()
    partition(rows)
    print("Split counts:", Counter((r["split"], r["class_id"]) for r in rows), flush=True)
    detector = ProduceDetector(args.device)
    CROPS.mkdir(parents=True, exist_ok=True)
    size = load_config()["classifier"]["image_size"]
    for i, row in enumerate(rows):
        if row["split"] not in {"train", "validation"}:
            continue
        with (ROOT / row["image_path"]).open("rb") as f:
            image = read_image(f)
        result = detector.analyze(image)
        row.update(detector_status=result["status"], detector_type=result["produce_type"] or "")
        if result["status"] == "segmented" and result["produce_type"] in {"apple", "orange"}:
            path = CROPS / (row["sha256"] + ".png")
            ImageOps.pad(result["segmented_image"], (size, size), method=Image.Resampling.LANCZOS,
                         color=(128, 128, 128)).save(path)
            row["processed_path"] = path.relative_to(ROOT).as_posix()
        if i % 50 == 0:
            print("Prepared", i, flush=True)
    write_csv(MANIFEST, list(rows[0]), rows)
    print(Counter((r["split"], r["class_id"]) for r in rows if r["processed_path"]), flush=True)


if __name__ == "__main__":
    main()
