from unittest.mock import Mock
from PIL import Image
import pytest

from src.app_pipeline import combine_results
from src.classifier import ProduceClassifiers
from src.config import ROOT
from src.images import capture_panel
from src.pipeline import analyze_image


def test_real_multispectral_photo_and_normal_panorama():
    with Image.open(ROOT / "demo/examples/kinnaur/apple1_1.jpg") as original:
        image, panel = capture_panel(original)
        assert panel["index"] == 4 and panel["count"] == 9 and image.size == (1920, 1080)
        assert image.tobytes() == original.crop(panel["box"]).tobytes()
    panorama = Image.new("RGB", (1440, 90), "gray")
    assert capture_panel(panorama) == (panorama, None)


def test_dark_strip_requests_color_photo():
    with pytest.raises(ValueError, match="natural-color"):
        capture_panel(Image.new("RGB", (1440, 90)))


def scored_view(detected, scores):
    image, crop = Image.new("RGB", (30, 40)), Image.new("RGB", (10, 15))
    detector, banana, fruit = Mock(), Mock(), Mock()
    banana.labels = ["apparently_fresh", "visible_spoilage"]
    detector.analyze.return_value = dict(status="segmented", produce_type=detected, segmented_image=crop)
    fruit.predict.return_value = dict(zip(("apple/apparently_fresh", "apple/visible_spoilage",
                                           "orange/apparently_fresh", "orange/visible_spoilage"), scores))
    view = analyze_image(image, detector=detector, classifier=ProduceClassifiers(banana, fruit))
    fruit.predict.assert_called_once_with(crop)
    banana.predict.assert_not_called()
    return view


def test_refined_identity_condition_and_mixed_fruit_retake():
    apple = scored_view("orange", [.90, .05, .02, .03])
    orange = scored_view("orange", [.01, .01, .01, .97])
    assert apple["produce_type"] == "apple" and apple["detector_produce_type"] == "orange"
    assert sum(apple["condition_probabilities"].values()) == pytest.approx(1)
    assert combine_results(["1","2"], [apple, orange])["error"] == "mismatched_produce_types"


def test_ambiguous_identity_never_reaches_fusion():
    view = scored_view("apple", [.1, .42, .1, .38])
    assert view["status"] == "uncertain_produce" and view["condition_probabilities"] is None
    assert "assessment" not in combine_results(["one"], [view])


def test_broad_model_requires_a_distinct_single_item():
    from PIL import ImageDraw
    from src.classifier import MIXED_LABELS
    from src.segmentation import foreground_crop

    photo = Image.new("RGB", (180, 140), "white")
    draw = ImageDraw.Draw(photo)
    draw.ellipse((42,32,138,96), fill=(10,110,25))
    banana, mixed = Mock(), Mock()
    banana.labels = ["apparently_fresh","visible_spoilage"]
    mixed.predict.return_value = {k: float(k == "cucumber/apparently_fresh") for k in MIXED_LABELS}
    bank = ProduceClassifiers(banana, Mock(), mixed)
    detection = dict(status="no_produce_detected", produce_type=None, allow_foreground=True)
    result = bank.assess_mixed(photo, detection)
    assert result["produce_type"] == "cucumber" and result["status"] == "success"
    assert result["mask"].getbbox() == result["crop_box"]
    assert result["segmentation_method"] == "GrabCut"
    assert bank.assess_mixed(photo, {**detection, "allow_foreground": False}) is None
    assert bank.assess_mixed(photo, {**detection, "status": "multiple_objects"}) is None
    with pytest.raises(ValueError):
        foreground_crop(Image.new("RGB", (50,50), "white"))
    two = Image.new("RGB",(200,150),"white")
    draw = ImageDraw.Draw(two)
    for x in (18,115):
        draw.ellipse((x,30,x+65,105), fill=(15,110,25))
    with pytest.raises(ValueError, match="Several"):
        foreground_crop(two)


def test_coco_candidate_must_be_confirmed_on_mask_before_reclassification():
    from src.classifier import MIXED_LABELS
    banana, broad = Mock(), Mock()
    banana.labels = ["apparently_fresh","visible_spoilage"]
    bank = ProduceClassifiers(banana, Mock(), broad)
    image = Image.new("RGB",(50,50))
    detector = Mock()
    def candidate(_):
        return dict(status="candidate_for_review", produce_type="broccoli", segmented_image=image.copy(),
                    mask=Image.new("L",image.size,255), crop_box=(0,0,50,50), error="Unsupported broccoli",
                    condition_probabilities=None)
    detector.analyze.side_effect = candidate
    melon = {k:float(k=="bitter melon/apparently_fresh") for k in MIXED_LABELS}
    other = {k:float(k=="cucumber/apparently_fresh") for k in MIXED_LABELS}
    broad.predict.side_effect = [melon,other,melon,melon]
    rejected = analyze_image(image, detector=detector,classifier=bank)
    assert rejected["status"] == "unsupported_produce" and rejected["mask"] is None
    assert rejected["condition_probabilities"] is None
    accepted = analyze_image(image, detector=detector,classifier=bank)
    assert accepted["produce_type"] == "bitter melon" and accepted["detector_produce_type"] == "broccoli"
    assert accepted["status"] == "success" and accepted["mask"] is not None
