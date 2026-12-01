import csv, pathlib, re, random

RAW_ROOT = pathlib.Path(
    "data/multiview-apples/raw/"
    "Multispectral images of apples for ripeness, sweetness and variety grading [Data set]/"
    "Ripeness Grading"
)
MANIFEST_OUT = pathlib.Path("data/manifests/multiview_manifest.csv")

# Day-number -> ripeness proxy. ASSUMPTION, not a verified label — documented as such.
# Adjust the cutoffs after you look at a handful of images (bruising/discoloration should
# visibly increase as day number rises; tune boundaries if days 1-18 don't split evenly).
def day_to_ripeness(day: int) -> str:
    if day <= 6:
        return "under-ripe"
    elif day <= 12:
        return "ripe"
    else:
        return "over-ripe"

LABEL_MAP = {
    "under-ripe": "apparently_fresh",
    "ripe": "apparently_fresh",
    "over-ripe": "visible_spoilage",
}

DAY_RE = re.compile(r"day (\d+)", re.IGNORECASE)
APPLE_RE = re.compile(r"APPLE (\d+)", re.IGNORECASE)
IMG_RE = re.compile(r"apple(\d+)_(\d+)\.jpg", re.IGNORECASE)

rows = []
for day_dir in sorted(RAW_ROOT.glob("day *"), key=lambda p: int(DAY_RE.search(p.name).group(1))):
    day_num = int(DAY_RE.search(day_dir.name).group(1))
    ripeness = day_to_ripeness(day_num)
    for variety_dir in sorted(d for d in day_dir.iterdir() if d.is_dir()):
        variety = variety_dir.name.strip().lower().replace(" ", "_")
        for apple_dir in sorted(variety_dir.glob("APPLE *"),
                                 key=lambda p: int(APPLE_RE.search(p.name).group(1))):
            apple_num = APPLE_RE.search(apple_dir.name).group(1)
            item_id = f"{variety}_apple{apple_num}_day{day_num}"
            for img in sorted(apple_dir.glob("*.jpg")):
                m = IMG_RE.match(img.name)
                if not m:
                    continue
                img_index = int(m.group(2))          # 1-9
                view_id = f"view{img_index}"           # angle/band slot within this capture
                rows.append([
                    str(img.relative_to(pathlib.Path("data/multiview-apples"))).replace("\\", "/"),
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
random.seed(42)
item_ids = sorted(set(r[3] for r in rows))   # r[3] = item_id column
random.shuffle(item_ids)
n = len(item_ids)
train_ids = set(item_ids[:int(.7 * n)])
val_ids = set(item_ids[int(.7 * n):int(.85 * n)])
# everything else -> test

def split_for(item_id: str) -> str:
    if item_id in train_ids:
        return "train"
    elif item_id in val_ids:
        return "val"
    else:
        return "test"

for row in rows:
    row[8] = split_for(row[3])  # fill in the split column (was blank placeholder)

if not rows:
    raise SystemExit(f"No apple images found under {RAW_ROOT}. Existing manifest was preserved.")

MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
with open(MANIFEST_OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "source", "source_image_id", "item_id", "view_id",
                      "produce_type", "original_label", "condition_label", "split"])
    writer.writerows(rows)

print(f"Wrote {len(rows)} rows to {MANIFEST_OUT}")
print(f"Items: {n} total -> {len(train_ids)} train / {len(val_ids)} val / {n - len(train_ids) - len(val_ids)} test")
