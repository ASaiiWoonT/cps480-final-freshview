import csv
from unittest.mock import Mock

import pytest
from PIL import Image, ImageOps
import torch

from scripts import train
from scripts.evaluate import metrics
from src.classifier import image_tensor
from src.pipeline import analyze_image


def test_raw_and_day3_prepared_inputs_match():
    raw = Image.new("RGB", (143, 269), (43, 67, 91))
    settings = dict(image_size=224, mean=[0.4] * 3, std=[0.2] * 3)
    prepared = ImageOps.pad(raw, (224, 224), method=Image.Resampling.LANCZOS, color=(128, 128, 128))
    assert torch.equal(image_tensor(raw, settings), image_tensor(prepared, settings))


def test_classifier_receives_original_after_single_detection():
    image = Image.new("RGB", (22, 31))
    detector, classifier = Mock(), Mock()
    detector.analyze.return_value = dict(status="segmented", segmented_image=image.crop((1, 2, 6, 9)))
    classifier.predict.return_value = {"apparently_fresh": 0.3, "visible_spoilage": 0.7}
    result = analyze_image(image, detector=detector, classifier=classifier)
    classifier.predict.assert_called_once_with(image)
    assert result["status"] == "success"
    assert result["condition_probabilities"]["visible_spoilage"] == 0.7


def test_abstentions_do_not_acquire_a_condition_label():
    classifier, detector = Mock(), Mock()
    detector.analyze.return_value = dict(status="multiple_objects", condition_probabilities=None)
    result = analyze_image(Image.new("RGB", (22, 31)), detector=detector, classifier=classifier)
    classifier.predict.assert_not_called()
    assert result["status"] == "multiple_objects"
    assert result["condition_probabilities"] is None


def test_paired_metrics_keep_negative_predictions_and_exclude_missing():
    rows = [dict(target=1, crop=""), dict(target=0, crop=0), dict(target=1, crop=0)]
    result = metrics(rows, "crop")
    assert result["n"] == 2
    assert result["confusion_matrix"] == [[1, 0], [1, 0]]


@pytest.mark.parametrize(("digest", "group"), [("photo-a", "session-b"), ("photo-b", "session-a")])
def test_rejects_split_leakage(tmp_path, monkeypatch, digest, group):
    manifest = tmp_path / "split.csv"
    training = dict(split="train", capture_group="session-a", sha256="photo-a", decision="include",
                    class_id="0", condition_label="apparently_fresh", image_path="train.jpg")
    validation = dict(training, split="validation", capture_group=group, sha256=digest, image_path="val.jpg")
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(training))
        writer.writeheader()
        writer.writerows([training, validation])
    monkeypatch.setattr(train, "MANIFEST", manifest)
    with pytest.raises(ValueError, match="Duplicate photo or overlapping capture group"):
        train.split_rows()
