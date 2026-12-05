import csv

import pytest

from scripts.evaluate_systems import summarize
from src.config import ROOT


def test_published_comparison_counts_every_session():
    with (ROOT / "results/day10/demo_sessions.csv").open(newline="") as handle:
        actual = summarize(csv.DictReader(handle))
    with (ROOT / "results/multiview/system_comparison.csv").open(newline="") as handle:
        expected = list(csv.DictReader(handle))
    assert [{k: str(v) for k, v in row.items()} for row in actual] == expected
    for row in actual:
        assert sum(row[k] for k in ("correct", "wrong", "uncertain", "retake")) == row["sessions"] == 19


def test_incomplete_session_is_not_silently_scored():
    with pytest.raises(ValueError, match="Incomplete"):
        summarize([dict(session="session1", n_views=1, source_label="Spoiled")])
