"""Extract the optional Gaikwad ripeness archive used to rebuild the apple manifest."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT
from src.dataset_download import extract_member


def prepare(dataset):
    raw = dataset / "raw"
    nested = dataset / "data/multiview-apples/raw"
    if nested.is_dir():
        raw.mkdir(parents=True, exist_ok=True)
        for path in nested.iterdir():
            if not (raw / path.name).exists():
                shutil.move(path, raw / path.name)
    archives = sorted(raw.glob("*/Ripeness Grading.zip"))
    if len(archives) != 1:
        raise ValueError(f"Expected one Ripeness Grading.zip in a dataset folder under {raw}")
    archive_path = archives[0]
    destination = archive_path.parent / archive_path.stem
    with ZipFile(archive_path) as archive:
        files = [info for info in archive.infolist() if not info.is_dir()]
        if not files:
            raise ValueError("The apple archive contains no files")
        # The publisher ZIP includes its own Ripeness Grading directory. Some
        # local copies start directly at day 1. Both layouts have one output root.
        wrapped = [PurePosixPath(info.filename).parts[0] == destination.name for info in files]
        if any(wrapped) and not all(wrapped):
            raise ValueError("The archive mixes top-level and nested apple images")
        extraction_root = destination.parent if all(wrapped) else destination
        for info in files:
            extract_member(archive, info, extraction_root)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/multiview-apples")
    args = parser.parse_args()
    try:
        print(f"Prepared apple dataset in {prepare(args.dataset)}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
