import csv
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.build_multiview_manifest import RAW_ROOT, build
from scripts.prepare_multiview_apples import prepare


@pytest.mark.parametrize("wrapped", [True, False])
def test_apple_archive_resumes_and_preserves_local_work(tmp_path, wrapped):
    photos = sorted((Path(__file__).resolve().parents[1] / "demo/examples/kinnaur").glob("*.jpg"))
    dataset = tmp_path / "dataset"
    raw = dataset / RAW_ROOT
    archive = raw.with_suffix(".zip")
    archive.parent.mkdir(parents=True)
    sample = Path("day 1/kinnaur/APPLE 1")
    with ZipFile(archive, "w") as zipped:
        # The v2 publisher ZIP uses a hyphen in one source filename.
        zipped.writestr((Path(raw.name if wrapped else "") / sample / "apple1-9.jpg").as_posix(), photos[0].read_bytes())
        for photo in photos:
            member = sample / photo.name
            zipped.write(photo, (Path(raw.name) / member if wrapped else member).as_posix())
    local = raw / sample / photos[0].name
    local.parent.mkdir(parents=True)
    local.write_bytes(photos[0].read_bytes())
    for _ in range(2):
        assert prepare(dataset) == raw
    manifest = tmp_path / "manifest.csv"
    build(dataset, manifest)
    with manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["view_id"] for row in rows] == ["view1", "view4", "view7", "view9"]
    assert rows[-1]["source_image_id"] == "apple1-9.jpg"
    assert {row["item_id"] for row in rows} == {"kinnaur_apple1_day1"}
    assert {row["condition_label"] for row in rows} == {"apparently_fresh"}
    original_manifest = manifest.read_bytes()
    with pytest.raises(SystemExit, match="No apple images"):
        build(tmp_path / "absent", manifest)
    assert manifest.read_bytes() == original_manifest
    local.write_bytes(b"existing local work")
    with pytest.raises(ValueError, match="Existing file differs"):
        prepare(dataset)
    assert local.read_bytes() == b"existing local work"
