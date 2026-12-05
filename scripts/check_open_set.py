"""Reassess the sixteen recorded broccoli and carrot crops from a COCO128 ZIP."""
import argparse
import csv
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image

from src.app_pipeline import assess_view, combine_results
from src.config import ROOT
from src.dataset_inspection import write_csv
from src.pipeline import load_models


def load_crop(archive, sample):
    category, image_id, annotation = sample.split("_")
    labels = archive.read(f"coco128/labels/train2017/{image_id}.txt").decode().splitlines()
    source_class, x, y, width, height = labels[int(annotation)].split()
    if source_class != category:
        raise ValueError(f"COCO annotation differs for {sample}")
    with Image.open(BytesIO(archive.read(f"coco128/images/train2017/{image_id}.jpg"))) as photo:
        # Expand the normalized annotation box by 12%, clip and truncate to pixels.
        x, y, width, height = map(float, (x, y, width, height))
        box = (max(0, int((x - .56 * width) * photo.width)),
               max(0, int((y - .56 * height) * photo.height)),
               min(photo.width, int((x + .56 * width) * photo.width)),
               min(photo.height, int((y + .56 * height) * photo.height)))
        return photo.convert("RGB").crop(box)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results/smoke/open-set.csv")
    args = parser.parse_args()
    models = load_models(args.device)
    records = []
    with (ROOT / "results/mixed_produce/out_of_scope.csv").open(newline="") as reference, ZipFile(args.archive) as archive:
        for row in csv.DictReader(reference):
            sample = row["sample"]
            view = assess_view(load_crop(archive, sample), models)
            if view["status"] == "processing_failed":
                raise RuntimeError(f"Assessment failed for {sample}")
            result = combine_results([sample], [view])
            records.append(dict(sample=sample, source_class=row["source_class"], status=view["status"],
                                decision=result.get("assessment", {}).get("decision", ""),
                                identity=view.get("produce_type") or ""))
    write_csv(args.output, list(records[0]), records)
    accepted = sum(bool(r["decision"]) for r in records)
    print(f"{len(records) - accepted} of {len(records)} outside-vocabulary crops declined. Results in {args.output}")


if __name__ == "__main__":
    main()
