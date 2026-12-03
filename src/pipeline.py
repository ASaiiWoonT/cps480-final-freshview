"""Single-view handoff for the FreshView app."""
from time import perf_counter

from PIL import Image

from src.classifier import ConditionClassifier as SingleConditionClassifier, ProduceClassifiers


class ModelLoadError(RuntimeError):
    """A required model could not be opened for assessment."""


def load_models(device="auto", *, banana_baseline=False):
    """Load the classifier and detector once, returning (detector, classifier)."""
    from src.classifier import APPLE_ORANGE_CHECKPOINT, APPLE_ORANGE_LABELS, ConditionClassifier, DEFAULT_CHECKPOINT, MIXED_CHECKPOINT, MIXED_LABELS
    from src.identification import ProduceDetector

    try:
        checkpoint = DEFAULT_CHECKPOINT
        classifier = ConditionClassifier(checkpoint, device=device)
        if not banana_baseline:
            checkpoint = APPLE_ORANGE_CHECKPOINT
            round_fruit = ConditionClassifier(checkpoint, device=device, labels=APPLE_ORANGE_LABELS)
            checkpoint = MIXED_CHECKPOINT
            mixed = ConditionClassifier(checkpoint, device=device, labels=MIXED_LABELS)
            classifier = ProduceClassifiers(classifier, round_fruit, mixed)
    except Exception as error:
        raise ModelLoadError(
            f"Could not load classifier models/{checkpoint.name} ({type(error).__name__}: {error}). "
            f"From the integrated branch run git restore -- models/{checkpoint.name}, "
            "or copy that file from the submission ZIP into models/, then retry."
        ) from error
    try:
        detector = ProduceDetector(device=device, refine_candidates=not banana_baseline)
        if banana_baseline:
            detector.supported = {"banana"}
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
        mixed = classifier.assess_mixed(image, result) if isinstance(classifier, ProduceClassifiers) else None
        if mixed is not None:
            result.update(mixed)
        elif result["status"] == "candidate_for_review":
            result.update(status="unsupported_produce", mask=None, crop_box=None, segmented_image=None)
        elif result["status"] == "segmented":
            result.update(status="success", error=None)
            if isinstance(classifier, ProduceClassifiers):
                result.update(classifier.assess(image, result))
            elif isinstance(classifier, SingleConditionClassifier) and result.get("produce_type") != "banana":
                result.update(status="unsupported_produce", error="This standalone checkpoint assesses bananas only.",
                              condition_probabilities=None)
            else:
                result["condition_probabilities"] = classifier.predict(image)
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
        "error": ("Load the produce detector and condition classifiers."
                  if valid else "Expected a nonempty PIL RGB image."),
    }
