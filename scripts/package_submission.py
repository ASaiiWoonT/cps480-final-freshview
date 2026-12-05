"""Build the CPS480 ZIP from the repository, licensed demo assets and frozen weights."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = "ultralytics-8.4.218.tar.gz"
SOURCE_HASH = "250a285602bb765ac8942621722d9bd1b00abd810794c6dccc46a30e303b1995"
MODEL_HASHES = {
    "models/banana_condition.pt": "acf86db1a2eb2bf214066485e0293b1448ee67de84632bf70898005aad2a5a90",
    "models/apple_orange_condition.pt": "a05ef4cdd18a91d5ff326ddeb72ca5fd2eb42fb54ead663e7745e5bf417d3bc1",
    "models/mixed_produce_condition.pt": "26b0d502b329e7a270fbd7f252ae97a1c268332223678bb10162273aaf9e3697",
    "models/yolo11n-seg.pt": "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152",
}


def checked(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected file fingerprint: {path}")
    return path


def files_to_pack():
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    files = {name: ROOT / name for name in raw.decode().split("\0")
             if name and not name.startswith(("docs/history/", "paper/provisional_report."))}
    for name, digest in MODEL_HASHES.items():
        files[name] = checked(ROOT / name, digest)
    receipts = json.loads((ROOT / "data/manifests/downloads/tr6_banana.json").read_text())
    tr6_hashes = {row["image_path"]: row["sha256"] for row in receipts["files"]}
    with (ROOT / "data/manifests/day3_demo_views.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["image_path"]
            files[name] = checked(ROOT / name, tr6_hashes[name])
    with (ROOT / "demo/sample_manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            files[row["file"]] = checked(ROOT / row["file"], tr6_hashes[row["source_path"]])
    with (ROOT / "data/manifests/agrifresh_splits.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                files[row["image_path"]] = checked(ROOT / row["image_path"], row["sha256"])
    name = "third_party/" + SOURCE_NAME
    files[name] = checked(ROOT / name, SOURCE_HASH)
    return files


def put(archive, name, data):
    info = ZipInfo(name, date_time=(2026, 12, 5, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def build_zip(target, files, prefix=""):
    """Verify each temporary archive before publishing it."""
    target.parent.mkdir(exist_ok=True)
    checksums = []
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                put(archive, prefix + name, data)
                checksums.append(f"{sha256(data).hexdigest()}  {name}\n")
            put(archive, prefix + "SHA256SUMS.txt", "".join(checksums).encode())
        with ZipFile(temporary) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"CRC failed for {bad}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{target} ({target.stat().st_size / 1024**2:.1f} MiB, {len(files)+1} files)")


def main():
    destination = ROOT / "submission"
    files = files_to_pack()
    paper = ROOT / "paper"
    sources = {"main.tex": paper / "final_report.tex",
               "dataset_references.bib": paper / "dataset_references.bib"}
    for name, path in files.items():
        if name.startswith(("paper/sections/", "paper/figures/")):
            sources[path.relative_to(paper).as_posix()] = path
    overleaf = destination / "FreshView_Overleaf.zip"
    build_zip(overleaf, sources)
    files["paper/FreshView_Overleaf.zip"] = overleaf
    build_zip(destination / "FreshView_Final.zip", files, prefix="FreshView/")


if __name__ == "__main__":
    main()
