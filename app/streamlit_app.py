"""Assess each uploaded view with the shared FreshView vision pipeline."""
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.app_pipeline import combine_results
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
st.write("Upload one to three views of the same banana. FreshView assesses each photo and combines the accepted set when every view passes.")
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

for column, result in zip(columns, st.session_state.get("view_results", [])):
    with column:
        show_result(result)
if "view_results" in st.session_state and len(uploads) > 1:
    combined = combine_results([f.name for f in uploads], st.session_state.view_results)
    st.markdown("### Combined assessment")
    if combined["status"] == "ok":
        assessment = combined["assessment"]
        label = assessment["decision"].replace("_", " ").capitalize()
        st.write(f"**{label}** · {len(uploads)} views")
        scores = combined["fused"]["fused"]
        st.write(f"Mean scores · Apparently fresh {scores['apparently_fresh']:.1%} · Visible spoilage {scores['visible_spoilage']:.1%}")
        st.caption(f"View disagreement {assessment['disagreement']:.1%} · Provisional uncertainty thresholds")
        if assessment["message"]:
            st.info(assessment["message"])
    else:
        st.info(combined["message"])
if uploads:
    st.button("New assessment", on_click=new_assessment, key="reset")

st.caption("FreshView assesses visible appearance. Food safety and shelf life require other information.")
