"""Single-view handoff for the FreshView app."""
from time import perf_counter

from PIL import Image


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
