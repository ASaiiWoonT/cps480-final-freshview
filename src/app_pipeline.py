"""
src/app_pipeline.py — connects TM1's analyze_image() to your fusion + uncertainty code.

Named app_pipeline.py (not pipeline.py) deliberately, to avoid colliding with TM1's
src/pipeline.py module — this file IMPORTS from theirs, it doesn't replace it.

# PLACEHOLDER: TM1_CLASSIFIER_READY
# While src/classifier.py is still a placeholder on TM1's side, analyze_image() will
# return status="not_ready" per interface_contract.md. This file handles that case
# explicitly (see STATUS_MESSAGES) rather than crashing or faking a result.
"""
from pathlib import Path
from typing import List

from src.images import read_image          # TM1's decode/orient helper
from src.pipeline import analyze_image      # TM1's real contract function SWAP
from src.multiview import ViewPrediction, fuse_predictions
from src.uncertainty import assess

# PLACEHOLDER: THRESHOLDS — must come from validation-data calibration (Day 8's
# scripts/calibrate_thresholds.py), not be eyeballed. Using provisional values so the
# pipeline is runnable today.
MAX_PROB_THRESHOLD = 0.70        # PLACEHOLDER
DISAGREEMENT_THRESHOLD = 0.30    # PLACEHOLDER

STATUS_MESSAGES = {
    "not_ready": "The condition classifier isn't connected yet (Team Member 1's work in "
                 "progress). Once it's ready, this exact pipeline will return real results.",
    "no_produce_detected": "No produce was detected in this image.",
    "unsupported_produce": "This produce type isn't supported yet.",
    "multiple_objects": "Multiple objects were detected — please photograph one item at a time.",
    "segmentation_failed": "Could not separate the produce from the background.",
    "invalid_image": "This file couldn't be read as an image.",
}


def run_multiview_pipeline(uploaded_files: List) -> dict:
    """
    uploaded_files: list of file-like objects from st.file_uploader (1-3 items).
    Returns a dict with status "ok" or "error", shaped for direct use by the Streamlit UI.
    """
    if not uploaded_files:
        return {"status": "error", "error": "no_upload",
                "message": "Please upload at least one photo."}
    if len(uploaded_files) > 3:
        return {"status": "error", "error": "too_many_views",
                "message": "Please upload at most 3 photos of the same item."}

    view_predictions = []
    produce_types = set()
    per_file_results = []   # keeps segmented images / confidences for display

    for f in uploaded_files:
        image = read_image(f)
        result = analyze_image(image)

        if result["status"] != "success":
            msg = STATUS_MESSAGES.get(result["status"], result.get("error") or result["status"])
            return {"status": "error", "error": result["status"], "message": msg}

        produce_types.add(result["produce_type"])
        probs = result["condition_probabilities"]  # keys: apparently_fresh / visible_spoilage
        view_predictions.append(ViewPrediction(view_id=f.name, probs=probs))
        per_file_results.append({
            "filename": f.name,
            "segmented_image": result["segmented_image"],
            "detection_confidence": result["detection_confidence"],
            "probs": probs,
            "processing_time_ms": result["processing_time_ms"],
        })

    if len(produce_types) > 1:
        return {"status": "error", "error": "mismatched_produce_types",
                "message": f"These photos look like different produce types "
                           f"({', '.join(produce_types)}). Please upload views of the same item."}

    fused = fuse_predictions(view_predictions)
    decision = assess(fused["fused"], fused["per_view"],
                       max_prob_threshold=MAX_PROB_THRESHOLD,
                       disagreement_threshold=DISAGREEMENT_THRESHOLD)

    return {
        "status": "ok",
        "produce_type": produce_types.pop(),
        "per_view": per_file_results,
        "fused": fused,
        "assessment": decision,
    }