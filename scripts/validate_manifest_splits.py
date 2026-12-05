"""
Validates data/manifests/multiview_manifest.csv:
1. No item_id appears in more than one split (train/val/test) (capture-day identifier).
2. Both condition labels (apparently_fresh, visible_spoilage) appear in every split.
Run: python scripts\\validate_manifest_splits.py
"""
import csv
import pathlib
from collections import defaultdict

MANIFEST = pathlib.Path(__file__).resolve().parents[1] / "data/manifests/multiview_manifest.csv"

def validate(path):
    item_to_splits = defaultdict(set)
    split_label_counts = defaultdict(lambda: defaultdict(int))

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        row_count = 0
        for row in reader:
            row_count += 1
            item_to_splits[row["item_id"]].add(row["split"])
            split_label_counts[row["split"]][row["condition_label"]] += 1

    errors = []
    if set(split_label_counts) != {"train", "val", "test"}:
        errors.append("Expected train, val and test partitions.")

    # Check 1: no item leaks across splits
    leaked = {item: splits for item, splits in item_to_splits.items() if len(splits) > 1}
    if leaked:
        errors.append(f"LEAKAGE: {len(leaked)} item_id(s) appear in multiple splits: {list(leaked.items())[:5]}...")

    # Check 2: both labels present in every split
    for split, counts in split_label_counts.items():
        if "apparently_fresh" not in counts or counts["apparently_fresh"] == 0:
            errors.append(f"MISSING LABEL: split '{split}' has no apparently_fresh examples")
        if "visible_spoilage" not in counts or counts["visible_spoilage"] == 0:
            errors.append(f"MISSING LABEL: split '{split}' has no visible_spoilage examples")

    print(f"Checked {row_count} rows across {len(item_to_splits)} unique items.")
    print()
    print("Per-split label counts:")
    for split in sorted(split_label_counts):
        print(f"  {split}: {dict(split_label_counts[split])}")

    print()
    if errors:
        print("FAILED validation:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)
    else:
        print("PASSED: capture-day item IDs are disjoint and both label proxies appear in every split.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    validate(parser.parse_args().manifest)
