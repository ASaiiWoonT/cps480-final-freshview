"""Assess each uploaded view with the shared FreshView vision pipeline."""
import logging

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.config import load_config
from src.images import read_image
from src.pipeline import ModelLoadError, analyze_image, load_models


def clear_results():
    st.session_state.pop("view_results", None)


def new_assessment():
    clear_results()
    # A new uploader starts empty, even when the next photos have the same names.
    st.session_state.upload_round += 1


def show_result(result):
    if result["status"] != "success":
        st.warning(result["error"])
        st.caption("Try another photo with one banana fully in view.")
        return
    scores = result["condition_probabilities"]
    label = max(scores, key=scores.get).replace("_", " ").capitalize()
    st.subheader(label)
    st.image(result["segmented_image"], caption="Detected banana", width="stretch")
    st.write(f"Apparently fresh {scores['apparently_fresh']:.1%} · Visible spoilage {scores['visible_spoilage']:.1%}")
    st.caption(f"Banana detection {result['detection_confidence']:.1%} · {result['processing_time_ms']:.0f} ms")


st.set_page_config(page_title="FreshView", page_icon="🍌", layout="wide")
st.title("FreshView")
st.write("Upload one to three views of the same banana. Each photo receives its own visible-condition result.")
if "vision_models" not in st.session_state and "model_error" not in st.session_state:
    with st.spinner("Loading banana models…"):
        try:
            st.session_state.vision_models = load_models()
        except ModelLoadError as error:
            st.session_state.model_error = str(error)
models = st.session_state.get("vision_models")
if models is None:
    st.warning(st.session_state.model_error)
    st.button("Retry model loading", on_click=st.session_state.pop, args=("model_error", None))

maximum = load_config()["multiview"]["maximum_views"]
st.session_state.setdefault("upload_round", 0)
uploads = st.file_uploader(
    "Choose photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
    help="JPEG or PNG, up to 10 MB and 20 megapixels per photo.",
    key=f"photos_{st.session_state.upload_round}", on_change=clear_results,
)
images = []
columns = []
if len(uploads) > maximum:
    st.error(f"Choose at most {maximum} photos. Remove the extra files to continue.")
elif uploads:
    columns = st.columns(len(uploads))
    for index, (column, upload) in enumerate(zip(columns, uploads), start=1):
        with column:
            try:
                image = read_image(upload)
            except ValueError as error:
                st.error(f"View {index} ({upload.name}): {error} Remove or replace this file.")
            else:
                images.append(image)
                st.image(image, caption=f"View {index}: {upload.name}", width="stretch")

ready = models is not None and bool(images) and len(images) == len(uploads)
if st.button("Assess visible condition", disabled=not ready, type="primary", key="assess"):
    detector, classifier = models
    results = []
    with st.spinner("Assessing photos…"):
        for image in images:
            try:
                result = analyze_image(image, detector=detector, classifier=classifier)
            except Exception:
                logging.exception("Failed to assess a FreshView photo")
                result = {"status": "processing_failed", "error": "Processing failed for this view. Please retry."}
            results.append(result)
    st.session_state.view_results = results

ready = models is not None and bool(images) and len(images) == len(uploads)
if st.button("Assess visible condition", disabled=not ready, type="primary", key="assess"):
    detector, classifier = models
    results = []
    with st.spinner("Assessing photos…"):
        for image in images:
            try:
                result = analyze_image(image, detector=detector, classifier=classifier)
            except Exception:
                logging.exception("Failed to assess a FreshView photo")
                result = {"status": "processing_failed", "error": "Processing failed for this view. Please retry."}
            results.append(result)
    st.session_state.view_results = results

for column, result in zip(columns, st.session_state.get("view_results", [])):
    with column:
        show_result(result)

successful = [
    (f"view_{i}", r["condition_probabilities"])
    for i, r in enumerate(st.session_state.get("view_results", []))
    if r.get("status") == "success"
]
if successful:
    from src.multiview import ViewPrediction, fuse_predictions
    from src.uncertainty import assess

    # PLACEHOLDER thresholds — must be selected from validation data (Day 5 task 5),
    # not left at these guessed values. Move to configs/experiment.yaml once calibrated.
    MAX_PROB_THRESHOLD = 0.6
    DISAGREEMENT_THRESHOLD = 0.3

    views = [ViewPrediction(view_id=vid, probs=probs) for vid, probs in successful]
    fusion_result = fuse_predictions(views)
    decision = assess(
        fusion_result["fused"],
        fusion_result["per_view"],
        MAX_PROB_THRESHOLD,
        DISAGREEMENT_THRESHOLD,
    )

    st.divider()
    st.subheader("Combined result across all views")
    fused_probs = fusion_result["fused"]
    st.write(f"Apparently fresh: {fused_probs['apparently_fresh']:.1%}")
    st.write(f"Visible spoilage: {fused_probs['visible_spoilage']:.1%}")

    if decision["decision"] == "uncertain":
        st.warning(decision["message"])
    elif decision["decision"] == "apparently_fresh":
        st.success("Apparently fresh")
    else:
        st.error("Visible spoilage detected")

if uploads:
    st.button("New assessment", on_click=new_assessment, key="reset")

st.caption(
    "This tool assesses the VISIBLE condition of produce from photographs. "
    "It is not a food-safety test and does not detect contamination, pathogens, "
    "or internal spoilage not visible on the surface."
)

for column, result in zip(columns, st.session_state.get("view_results", [])):
    with column:
        show_result(result)
if uploads:
    st.button("New assessment", on_click=new_assessment, key="reset")

st.caption("FreshView assesses visible appearance. Food safety and shelf life require other information.")