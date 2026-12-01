"""Verify each deployed condition checkpoint against its split manifest and count its training images."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.config import ROOT
from src.dataset_inspection import file_sha256, write_csv


def main():
    counts = Counter()
    specs = [("banana_condition","day3_splits","day6"), ("apple_orange_condition","apple_orange_splits","produce"),
             ("mixed_produce_condition","agrifresh_splits","mixed_produce")]
    for model, manifest_name, results in specs:
        path = ROOT / "models" / (model + ".pt")
        manifest = ROOT / "data/manifests" / (manifest_name + ".csv")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        reference = json.loads((ROOT / "results" / results / "training.json").read_text())
        if (file_sha256(manifest) != weights["manifest_sha256"] or
                file_sha256(path) != reference["checkpoint_sha256"]):
            raise ValueError(f"Checkpoint provenance mismatch: {model}")
        seen, groups = set(), {}
        with manifest.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["split"] not in {"train","validation","test"}:
                    continue
                group = (r.get("source", "sultana_v1"), r["capture_group"])
                if groups.setdefault(group, r["split"]) != r["split"] or r["sha256"] in seen:
                    raise ValueError(f"Overlapping photo or capture group in {manifest_name}")
                seen.add(r["sha256"])
                if r["split"] == "train" and r["processed_path"]:
                    counts[(model,group[0],r.get("produce_type","banana"),r["condition_label"])] += 1
        expected = reference.get("train_images", reference.get("train_crops"))
        if sum(v for k,v in counts.items() if k[0] == model) != expected:
            raise ValueError(f"Training rows differ from recorded count: {model}")
    fields = ["checkpoint","source","produce","condition","training_examples"]
    rows = [dict(zip(fields, (*k, count))) for k,count in sorted(counts.items())]
    write_csv(ROOT / "results/mixed_produce/training_sources.csv", fields, rows)
    for k in specs:
        print(k[0], sum(v for a,v in counts.items() if a[0] == k[0]), "training examples")


if __name__ == "__main__":
    main()
