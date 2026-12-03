"""Verify AgriFreshNET v1, exclude augmentations, and build date-grouped produce partitions."""
from collections import Counter
from datetime import datetime
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageOps
from src.config import ROOT
from src.dataset_download import RangeReader
from src.dataset_inspection import difference_hash, file_sha256, write_csv

URL = "https://data.mendeley.com/public-files/datasets/42m5tb7yv9/files/7b216853-8f3b-47fd-b1ae-df88a367a1d1/file_downloaded"
SIZE = 347828971
SHA256 = "6607a48bf2817f9dfc8d4a1c32ce663c1d8308b4b1251e9bf65f074fcac53f11"
MANIFEST = ROOT / "data/manifests/agrifresh_splits.csv"


def fetch():
    path = ROOT / ".cache/agrifresh-v1.zip"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(".part")
        with RangeReader(URL, SIZE, block_size=16*1024**2) as reader, temp.open("wb") as output:
            while data := reader.read(16*1024**2):
                output.write(data)
        if file_sha256(temp) != SHA256:
            raise ValueError("AgriFreshNET archive fingerprint mismatch")
        temp.replace(path)
    elif file_sha256(path) != SHA256:
        raise ValueError("Unexpected cached AgriFreshNET archive")
    return path


def split_days(rows):
    """Sample whole dates and minimize imbalance across foods and conditions."""
    days = sorted({r["capture_group"] for r in rows})
    classes = sorted({r["class_id"] for r in rows})
    counts = np.zeros((len(days), len(classes)), dtype=int)
    for row in rows:
        counts[days.index(row["capture_group"]), classes.index(row["class_id"])] += 1
    rng = np.random.default_rng(42)
    best, assignment = float("inf"), None
    for _ in range(16000):
        choices = rng.choice(3, size=len(days), p=(.7,.15,.15))
        totals = np.stack([counts[choices == i].sum(axis=0) for i in range(3)])
        if np.any(totals < 3):
            continue
        score = float(((totals/counts.sum(axis=0) - np.array([[.7],[.15],[.15]]))**2).mean())
        if score < best:
            best, assignment = score, choices
    if assignment is None:
        raise ValueError("Insufficient dated class coverage for grouped splits")
    lookup = dict(zip(days, assignment))
    for row in rows:
        row["split"] = ("train","validation","test")[lookup[row["capture_group"]]]


def source_rows(archive):
    from src.classifier import MIXED_LABELS
    rows, seen = [], set()
    for info in sorted(archive.infolist(), key=lambda i: i.filename):
        path = PurePosixPath(info.filename)
        folder = re.fullmatch(r"(fresh|rotten)\s+([a-z]+)\s*\(.*\)", path.parent.name.lower())
        date = re.search(r"(?<!\d)(20\d{6})(?!\d)", path.name)
        if not folder or not date or not re.match(r"^(img|whatsapp)", path.name, re.I):
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        day = datetime.strptime(date[1], "%Y%m%d").date().isoformat()
        fruit = folder[2].replace("bittermelon", "bitter melon")
        condition = "apparently_fresh" if folder[1] == "fresh" else "visible_spoilage"
        data = archive.read(info)
        with Image.open(BytesIO(data)) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            if pixels in seen:
                continue
            seen.add(pixels)
            dhash = difference_hash(image)
        sha = hashlib.sha256(data).hexdigest()
        dest = ROOT / "data/raw/agrifresh" / (sha + path.suffix.lower())
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or file_sha256(dest) != sha:
            dest.write_bytes(data)
        rows.append(dict(source="agrifresh_v1", source_member=info.filename, image_path=dest.relative_to(ROOT).as_posix(),
                         produce_type=fruit, condition_label=condition, class_id=MIXED_LABELS.index(f"{fruit}/{condition}"),
                         capture_group=day, sha256=sha, dhash=dhash, split="", processed_path=""))
    split_days(rows)
    # Screen similar images across partitions; exclude cross-split matches regardless of label.
    from scipy.spatial import cKDTree
    bits = np.array([[int(b) for b in f"{int(r['dhash'],16):064b}"] for r in rows], dtype=np.int8)
    pairs = cKDTree(bits).query_pairs(r=4, p=1)
    excluded = {idx for a,b in pairs if rows[a]["split"] != rows[b]["split"] for idx in (a,b)}
    for i in excluded:
        rows[i]["split"] = "near_duplicate"
    return rows


def main():
    from scripts.prepare_dataset import read_rows
    from src.classifier import MIXED_LABELS
    with ZipFile(fetch()) as archive:
        rows = source_rows(archive)
    for name in ("day3_splits.csv","apple_orange_splits.csv"):
        for row in read_rows(ROOT / "data/manifests" / name):
            if row["split"] not in {"train","validation","test"}:
                continue
            fruit = row.get("produce_type", "banana")
            label = row["condition_label"]
            rows.append(dict(source="sultana_v1",source_member=row["image_path"].split("/Original Image/")[-1],
                             image_path=row["image_path"], produce_type=fruit, condition_label=label,
                             class_id=MIXED_LABELS.index(f"{fruit}/{label}"), capture_group=row["capture_group"],
                             sha256=row["sha256"], dhash=row.get("dhash",""), split=row["split"], processed_path=""))
    for row in rows:
        if row["split"] in {"train","validation"}:
            path = ROOT / "data/processed/mixed_produce" / (row["sha256"]+".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with Image.open(ROOT / row["image_path"]) as raw:
                    photo = ImageOps.exif_transpose(raw).convert("RGB")
                ImageOps.pad(photo,(224,224),method=Image.Resampling.LANCZOS,color=(128,128,128)).save(path)
            row["processed_path"] = path.relative_to(ROOT).as_posix()
    active = [r for r in rows if r["split"] in {"train","validation","test"}]
    if len({r["sha256"] for r in active}) != len(active):
        raise ValueError("Duplicate example across sources")
    write_csv(MANIFEST, list(rows[0]), rows)
    print(Counter((r["source"],r["split"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
