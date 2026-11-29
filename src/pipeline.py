"""Single-view handoff for the FreshView app."""
from time import perf_counter

from PIL import Image


class ModelLoadError(RuntimeError):
    """A required model could not be opened for assessment."""


def load_models(device="auto"):
    """Load the classifier and detector once, returning (detector, classifier)."""
    from src.classifier import ConditionClassifier
    from src.identification import ProduceDetector

    try:
        classifier = ConditionClassifier(device=device)
    except Exception as error:
        raise ModelLoadError(
            "Could not load the banana classifier. Check models/banana_condition.pt "
            "against the Day 6 checkpoint and retry."
        ) from error
    try:
        detector = ProduceDetector(device=device)
    except Exception as error:
        raise ModelLoadError(
            "Could not load the produce detector. Run python scripts/test_yolo.py "
            "--device cpu from the project folder and retry."
        ) from error
    return detector, classifier


def analyze_image(image, *, detector=None, classifier=None):
    """Reuse a loaded detector and classifier for each view of the same item."""
    start = perf_counter()
    valid = isinstance(image, Image.Image) and image.mode == "RGB" and min(image.size) > 0
    if valid and detector is not None and classifier is not None:
        result = detector.analyze(image)
        if result["status"] == "segmented":
            result["condition_probabilities"] = classifier.predict(image)
            result.update(status="success", error=None)
        result["processing_time_ms"] = round((perf_counter() - start) * 1000, 1)
        return result
    return {
        "status": "not_ready" if valid else "invalid_image",
        "produce_type": None,
        "detection_confidence": None,
        "mask": None,
        "crop_box": None,
        "segmented_image": None,
        "condition_probabilities": None,
        "processing_time_ms": None,
        "error": ("Load the produce detector and banana condition classifier."
                  if valid else "Expected a nonempty PIL RGB image."),
    }
