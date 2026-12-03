"""
Run from the repo root:  python setup_dataset.py
Flattens the duplicate data\\multiview-apples\\data\\multiview-apples nesting,
extracts Ripeness Grading.zip, and prints the resulting folder structure.
No PowerShell quoting issues -- Python handles spaces/brackets in paths fine.
"""
import shutil, zipfile
from pathlib import Path

ROOT = Path("data/multiview-apples")
NESTED = ROOT / "data" / "multiview-apples"
RAW = ROOT / "raw"

# 1. Flatten duplicate nesting if it exists
if (NESTED / "raw").is_dir():
    nested_raw = NESTED / "raw"
    RAW.mkdir(parents=True, exist_ok=True)
    for item in nested_raw.iterdir():
        dest = RAW / item.name
        if not dest.exists():
            shutil.move(str(item), str(dest))
    # Preserve any colliding files and unrelated data in the original tree.
    print("Flattened duplicate nested folder.")
else:
    print("No duplicate nesting found, skipping flatten step.")

# 2. Find the dataset folder and the Ripeness Grading.zip inside it
candidates = list(RAW.glob("*apples*")) or list(RAW.glob("*Multispectral*"))
if not candidates:
    print("Could not auto-find the dataset folder under raw/. Contents of raw/:")
    for p in sorted(RAW.glob("*")):
        print(" -", p.name)
    raise SystemExit(1)

dataset_dir = candidates[0]
ripeness_zip = dataset_dir / "Ripeness Grading.zip"
if not ripeness_zip.exists():
    print(f"Could not find Ripeness Grading.zip in {dataset_dir}")
    raise SystemExit(1)

# 3. Extract it
extract_to = dataset_dir / "Ripeness Grading"
if not extract_to.exists():
    with zipfile.ZipFile(ripeness_zip) as z:
        z.extractall(extract_to)
    print(f"Extracted Ripeness Grading.zip to {extract_to}")
else:
    print(f"{extract_to} already exists, skipping extraction.")

# 4. Print structure (first 60 entries) so we can write the manifest parser
print("\n--- Folder structure (first 60 items) ---")
count = 0
for p in sorted(extract_to.rglob("*")):
    print(p.relative_to(extract_to))
    count += 1
    if count >= 60:
        break
