"""Combine the model-backed views of one produce item."""
import logging

from src.images import read_image
from src.config import load_config
from src.multiview import ViewPrediction, fuse_predictions
from src.pipeline import analyze_image, load_models
from src.uncertainty import assess

# Team Member 2's provisional demo settings. No paired calibration set is available.
_thresholds = load_config()["uncertainty"]
MAX_PROB_THRESHOLD = _thresholds["confidence_threshold"]
DISAGREEMENT_THRESHOLD = _thresholds["disagreement_threshold"]


def _count_error(count):
    return {"status": "error", "error": "no_upload" if count == 0 else "too_many_views",
            "message": "Choose one to three photos of the same fruit or vegetable.", "per_view": []}


def combine_results(names, results):
    """Retain every view; offer a combined decision only if all submitted views passed."""
    if len(names) != len(results):
        raise ValueError("Each view needs its own filename and result.")
    if not 1 <= len(results) <= 3:
        return _count_error(len(results))
    per_view = [
        {**result, "filename": name, "probs": result.get("condition_probabilities")}
        for name, result in zip(names, results, strict=True)
    ]
    for view in per_view:
        if view["status"] != "success":
            return {"status": "error", "error": view["status"], "per_view": per_view,
                    "message": "Replace the declined view to obtain a combined assessment."}
    types = {v.get("produce_type") for v in per_view}
    if len(types) != 1:
        return {"status": "error", "error": "mismatched_produce_types", "per_view": per_view,
                "message": "Use photos of the same item for a combined assessment."}
    # Positions distinguish different uploads with identical filenames.
    views = [ViewPrediction(f"view_{i}", view["probs"]) for i, view in enumerate(per_view, 1)]
    fused = fuse_predictions(views)
    decision = assess(fused["fused"], fused["per_view"], MAX_PROB_THRESHOLD, DISAGREEMENT_THRESHOLD)
    return {"status": "ok", "produce_type": types.pop(), "per_view": per_view,
            "fused": fused, "assessment": decision}


def assess_view(image, models):
    """Keep other views available if inference fails for one photo."""
    detector, classifier = models
    try:
        return analyze_image(image, detector=detector, classifier=classifier)
    except Exception:
        logging.exception("Failed to assess a FreshView photo")
        return {"status": "processing_failed", "error": "Processing failed for this view. Please retry.",
                "condition_probabilities": None}


def run_multiview_pipeline(uploaded_files, *, models=None):
    """File-like uploads, as in Streamlit. Pass preloaded models for repeated calls."""
    if not 1 <= len(uploaded_files) <= 3:
        return _count_error(len(uploaded_files))
    if models is None:
        models = load_models()
    results = []
    for upload in uploaded_files:
        try:
            image = read_image(upload)
        except ValueError as error:
            results.append({"status": "invalid_image", "error": str(error), "condition_probabilities": None})
        else:
            results.append(assess_view(image, models))
    return combine_results([f.name for f in uploaded_files], results)
