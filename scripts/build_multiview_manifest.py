"""Build reproducible capture groups from extracted apple orientations."""
import argparse
import csv
import pathlib
import random
import re

DATASET = pathlib.Path(__file__).resolve().parents[1] / "data/multiview-apples"
RAW_ROOT = pathlib.Path(
    "raw/"
    "Multispectral images of apples for ripeness, sweetness and variety grading [Data set]/"
    "Ripeness Grading"
)
MANIFEST_OUT = DATASET.parent / "manifests/multiview_manifest.csv"

# Storage day is a proxy from the project protocol. It cannot verify a defect.
def day_to_ripeness(day: int) -> str:
    if day <= 6:
        return "under-ripe"
    if day <= 12:
        return "ripe"
    return "over-ripe"

LABEL_MAP = {
    "under-ripe": "apparently_fresh",
    "ripe": "apparently_fresh",
    "over-ripe": "visible_spoilage",
}

DAY_RE = re.compile(r"day (\d+)", re.IGNORECASE)
APPLE_RE = re.compile(r"APPLE (\d+)", re.IGNORECASE)
IMG_RE = re.compile(r"apple(\d+)[_-](\d+)\.jpg", re.IGNORECASE)

def numbered_directories(parent, pattern):
    directories = []
    for path in parent.glob("*"):
        match = pattern.fullmatch(path.name)
        if match and path.is_dir():
            directories.append((int(match.group(1)), path))
    return sorted(directories)


def build(dataset, output):
    raw_root = dataset / RAW_ROOT
    rows = []
    for day_num, day_dir in numbered_directories(raw_root, DAY_RE):
        ripeness = day_to_ripeness(day_num)
        for variety_dir in sorted(d for d in day_dir.iterdir() if d.is_dir()):
            variety = variety_dir.name.strip().lower().replace(" ", "_")
            for apple_num, apple_dir in numbered_directories(variety_dir, APPLE_RE):
                item_id = f"{variety}_apple{apple_num}_day{day_num}"
                views = []
                for img in apple_dir.iterdir():
                    match = IMG_RE.fullmatch(img.name)
                    if match and img.is_file():
                        views.append((int(match.group(2)), img))
                for index, img in sorted(views):
                    view_id = f"view{index}"
                    rows.append([
                        img.relative_to(dataset).as_posix(),
                        "mendeley-apples-ripeness",
                        img.name,
                        item_id,
                        view_id,
                        "apple",
                        ripeness,
                        LABEL_MAP[ripeness],
                        "",  # split filled in step 2
                    ])

    # --- Assign splits by item_id, so every view of one apple stays together ---
    item_ids = sorted(set(r[3] for r in rows))   # r[3] = item_id column
    random.Random(42).shuffle(item_ids)
    n = len(item_ids)
    train_ids = set(item_ids[:int(.7 * n)])
    val_ids = set(item_ids[int(.7 * n):int(.85 * n)])
    # everything else -> test

    def split_for(item_id: str) -> str:
        if item_id in train_ids:
            return "train"
        if item_id in val_ids:
            return "val"
        return "test"

    for row in rows:
        row[8] = split_for(row[3])

    if not rows:
        raise SystemExit(f"No apple images found under {raw_root}. Existing manifest was preserved.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "source", "source_image_id", "item_id", "view_id",
                          "produce_type", "original_label", "condition_label", "split"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output}")
    print(f"Items: {n} total -> {len(train_ids)} train / {len(val_ids)} val / {n - len(train_ids) - len(val_ids)} test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=pathlib.Path, default=DATASET)
    parser.add_argument("--output", type=pathlib.Path, default=MANIFEST_OUT)
    args = parser.parse_args()
    build(args.dataset, args.output)


if __name__ == "__main__":
    main()
