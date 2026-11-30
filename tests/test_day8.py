import csv
import json

import pytest

from scripts.evaluate_holdout import summarize
from scripts.train import MANIFEST
from src.config import ROOT

LABELS = ["apparently_fresh", "visible_spoilage"]


def record(target, predicted, returned):
    return dict(target=target, classifier_prediction=predicted, pipeline_prediction=returned,
                resolution_prediction=predicted, pipeline_status="no_produce_detected" if returned == "" else "success",
                capture_group="example", classifier_ms=1.0, pipeline_ms=4.0)


def test_abstentions_and_spoiled_as_fresh_have_separate_counts():
    result = summarize([record(0, 0, 0), record(1, 0, 0), record(1, 1, "")], LABELS)
    assert result["classifier_all"]["confusion_matrix"] == [[1, 0], [1, 1]]
    assert result["pipeline_returned"]["n"] == 2
    assert result["pipeline_coverage"] == pytest.approx(2/3)
    assert result["pipeline_correct_fraction_all"] == pytest.approx(1/3)
    assert result["spoiled_as_fresh"] == dict(spoiled_photos=2, classifier_false_fresh=1,
                                             pipeline_false_fresh=1, pipeline_declined_spoiled=1)


def test_completely_declined_split_has_no_returned_accuracy():
    result = summarize([record(0, 0, ""), record(1, 1, "")], LABELS)
    assert result["pipeline_returned"] == {"n": 0}
    assert result["pipeline_correct_fraction_all"] == result["pipeline_coverage"] == 0


def test_export_has_exactly_the_test_manifest_and_consistent_scores():
    path = ROOT / "results/day8"
    summary = json.loads((path / "summary.json").read_text())
    with MANIFEST.open(newline="") as handle:
        target_rows = {r["sha256"]: r for r in csv.DictReader(handle) if r["split"] == "test"}
    with (path / "predictions.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == len(target_rows) == summary["n"]
    assert {r["sha256"] for r in records} == set(target_rows)
    for row in records:
        source = target_rows[row["sha256"]]
        assert row["split"] == source["split"] == "test"
        assert row["image_path"] == source["image_path"] and row["target"] == source["class_id"]
        assert row["capture_group"] == source["capture_group"]
        row["target"] = int(row["target"])
        row["classifier_prediction"] = int(row["classifier_prediction"])
        row["resolution_prediction"] = int(row["resolution_prediction"])
        assert float(row["classifier_p_fresh"]) + float(row["classifier_p_spoiled"]) == pytest.approx(1)
        if row["pipeline_status"] == "success":
            row["pipeline_prediction"] = int(row["pipeline_prediction"])
            assert float(row["pipeline_p_fresh"]) + float(row["pipeline_p_spoiled"]) == pytest.approx(1)
        else:
            assert row["pipeline_prediction"] == row["pipeline_p_fresh"] == row["pipeline_p_spoiled"] == ""
            assert row["error"]
        for key in ("classifier_ms", "pipeline_ms"):
            row[key] = float(row[key])
    recomputed = summarize(records, LABELS)
    assert recomputed == {key: summary[key] for key in recomputed}
