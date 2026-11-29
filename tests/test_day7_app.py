from io import BytesIO
from unittest.mock import Mock

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from src import pipeline
from src.config import ROOT


def upload(name, mode="RGB", fmt="PNG", size=(32, 24), exif=None):
    buffer = BytesIO()
    image = Image.new(mode, size)
    image.save(buffer, format=fmt, **({"exif": exif} if exif else {}))
    return name, buffer.getvalue(), f"image/{fmt.lower()}"


def start_app():
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=20).run()
    assert not app.exception
    return app


@pytest.fixture
def models(monkeypatch):
    detector, classifier = Mock(), Mock()

    def segmented(image):
        return dict(status="segmented", error=None, segmented_image=image.copy(), detection_confidence=0.90)

    detector.analyze.side_effect = segmented
    classifier.predict.return_value = {"apparently_fresh": 0.75, "visible_spoilage": 0.25}
    loader = Mock(return_value=(detector, classifier))
    monkeypatch.setattr(pipeline, "load_models", loader)
    return loader, detector, classifier


@pytest.mark.parametrize("count", [1, 2, 3])
def test_upload_assess_replace_and_reset(models, count):
    loader, _, classifier = models
    app = start_app()
    assert app.button(key="assess").disabled
    files = [upload(f"view-{i}.png", size=(20+i, 30)) for i in range(count)]
    app.file_uploader[0].set_value(files).run()
    assert not app.button(key="assess").disabled
    app.button(key="assess").click().run()
    assert not app.exception
    assert [s.value for s in app.subheader] == ["Apparently fresh"] * count
    assert [call.args[0].size for call in classifier.predict.call_args_list] == [(20+i, 30) for i in range(count)]
    app.run()
    assert len(app.subheader) == count
    loader.assert_called_once()
    assert classifier.predict.call_count == count
    app.file_uploader[0].set_value([upload("view-0.png", size=(10, 20))]).run()
    assert not app.subheader
    app.button(key="reset").click().run()
    assert not app.file_uploader[0].value and app.button(key="assess").disabled


def test_exif_jpeg_and_rgba_png_reach_pipeline_in_upload_order(models):
    _, detector, _ = models
    orientation = Image.Exif()
    orientation[274] = 6
    app = start_app()
    files = [upload("portrait.jpg", fmt="JPEG", size=(320, 160), exif=orientation),
             upload("transparent.png", mode="RGBA", size=(90, 240))]
    app.file_uploader[0].set_value(files).run()
    app.button(key="assess").click().run()
    assert [(args[0].mode, args[0].size) for args, _ in detector.analyze.call_args_list] == [
        ("RGB", (160, 320)), ("RGB", (90, 240))
    ]


def test_rejects_four_photos_and_corrupt_upload(models):
    app = start_app()
    app.file_uploader[0].set_value([upload(f"{i}.png") for i in range(4)]).run()
    assert "at most 3" in app.error[0].value and app.button(key="assess").disabled
    app.file_uploader[0].set_value([upload("good.png"), ("bad.jpg", b"invalid", "image/jpeg")]).run()
    assert "bad.jpg" in app.error[0].value and app.button(key="assess").disabled
    models[1].analyze.assert_not_called()


def test_failed_views_preserve_other_results(models):
    _, detector, classifier = models
    detector.analyze.side_effect = [
        RuntimeError("inference failed"),
        dict(status="no_produce_detected", error="No candidate produce detected.", condition_probabilities=None),
        dict(status="segmented", segmented_image=Image.new("RGB", (10, 10)), detection_confidence=0.8),
    ]
    app = start_app()
    app.file_uploader[0].set_value([upload(f"{i}.png") for i in range(3)]).run()
    app.button(key="assess").click().run()
    assert not app.exception and len(app.warning) == 2
    assert "Processing failed" in app.warning[0].value and "No candidate" in app.warning[1].value
    assert [s.value for s in app.subheader] == ["Apparently fresh"]
    classifier.predict.assert_called_once()


def test_retry_after_missing_checkpoint(models):
    loader, detector, classifier = models
    loader.side_effect = [pipeline.ModelLoadError("Could not load the banana classifier."), (detector, classifier)]
    app = start_app()
    assert "classifier" in app.warning[0].value
    assert app.button(key="assess").disabled
    app.button[0].click().run()
    assert not app.warning and not app.exception
    app.file_uploader[0].set_value([upload("restored.png")]).run()
    assert not app.button(key="assess").disabled


@pytest.mark.parametrize("failed_model", ["classifier", "detector"])
def test_model_startup_error_identifies_component(monkeypatch, failed_model):
    classifier, detector = Mock(), Mock()
    broken = classifier if failed_model == "classifier" else detector
    broken.side_effect = FileNotFoundError("weights")
    monkeypatch.setattr("src.classifier.ConditionClassifier", classifier)
    monkeypatch.setattr("src.identification.ProduceDetector", detector)
    with pytest.raises(pipeline.ModelLoadError, match=failed_model) as caught:
        pipeline.load_models("cpu")
    assert isinstance(caught.value.__cause__, FileNotFoundError)
    if failed_model == "classifier":
        detector.assert_not_called()


def test_upload_rejects_photo_over_pixel_limit(models):
    app = start_app()
    app.file_uploader[0].set_value([upload("large.png", mode="1", size=(5001, 4000))]).run()
    assert "20 megapixels" in app.error[0].value
    assert app.button(key="assess").disabled
    models[1].analyze.assert_not_called()


@pytest.mark.parametrize("data", [b"invalid", b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n"])
def test_bad_upload_never_invokes_detector_library_image_opener(monkeypatch, data):
    from src.images import read_image

    generic_opener = Mock(side_effect=AssertionError("Unexpected decoder lookup"))
    monkeypatch.setattr(Image, "open", generic_opener)
    with pytest.raises(ValueError, match="could not be read"):
        read_image(BytesIO(data))
    generic_opener.assert_not_called()
