"""Build the CPS480 ZIP from the repository, licensed demo assets and frozen weights."""
import csv
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NAME = "ultralytics-8.4.218.tar.gz"
SOURCE_URL = "https://files.pythonhosted.org/packages/39/3a/f16e16c11546034d04f848b8a28eec36ae59b4d196ffb53701c5ef84c55d/" + SOURCE_NAME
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
    files = {name: ROOT / name for name in raw.decode().split("\0") if name}
    for name, digest in MODEL_HASHES.items():
        files[name] = checked(ROOT / name, digest)
    with (ROOT / "demo/sample_manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            original = ROOT / row["source_path"]
            files[row["file"]] = original if original.is_file() else ROOT / row["file"]
    with (ROOT / "data/manifests/agrifresh_splits.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                files[row["image_path"]] = checked(ROOT / row["image_path"], row["sha256"])
    source = ROOT / ".cache/submission" / SOURCE_NAME
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE_URL, timeout=60) as response:
            data = response.read()
        if sha256(data).hexdigest() != SOURCE_HASH:
            raise ValueError("Unexpected Ultralytics source archive")
        source.write_bytes(data)
    files["third_party/" + SOURCE_NAME] = checked(source, SOURCE_HASH)
    dist = distribution("ultralytics")
    if dist.version != "8.4.218":
        raise ValueError("Build with the pinned Ultralytics version")
    license_path = next(p for p in dist.files if str(p).endswith(".dist-info/licenses/LICENSE"))
    files["third_party/Ultralytics-LICENSE.txt"] = Path(dist.locate_file(license_path))
    return files


def put(archive, name, data):
    info = ZipInfo("FreshView/" + name, date_time=(2026, 12, 1, 0, 0, 0))
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)


def main():
    target = ROOT / "submission/FreshView_CPS480_Group_Submission.zip"
    target.parent.mkdir(exist_ok=True)
    files = files_to_pack()
    checksums = []
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                put(archive, name, data)
                checksums.append(f"{sha256(data).hexdigest()}  {name}\n")
            put(archive, "SHA256SUMS.txt", "".join(checksums).encode())
        with ZipFile(temporary) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"CRC failed for {bad}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{target} ({target.stat().st_size / 1024**2:.1f} MiB, {len(files)+1} files)")


if __name__ == "__main__":
    main()
