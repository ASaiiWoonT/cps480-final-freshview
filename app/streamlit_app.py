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


def preview(image):
    thumb = image.copy()
    thumb.thumbnail((400, 230))
    return thumb


def show_result(result):
    if result["status"] != "success":
        st.warning(result["error"])
        st.caption("Try another photo with one supported fruit or vegetable fully in view.")
        return
    fruit = result.get("produce_type") or "produce"
    scores = result["condition_probabilities"]
    label = max(scores, key=scores.get).replace("_", " ").capitalize()
    st.subheader(label)
    if panel := result.get("source_panel"):
        st.caption(f"Exposure strip · panel {panel['index']} of {panel['count']} used as one view")
    st.image(preview(result["segmented_image"]), caption=f"Detected {fruit}", width="content")
    st.write(f"Apparently fresh {scores['apparently_fresh']:.1%} · Visible spoilage {scores['visible_spoilage']:.1%}")
    method = result.get("segmentation_method", "YOLO mask")
    details = [method]
    if result.get("detection_confidence") is not None:
        detected = result.get("detector_produce_type") or fruit
        details.append(f"{detected.capitalize()} detection {result['detection_confidence']:.1%}")
    if result.get("identity_confidence") is not None:
        details.append(f"{fruit.capitalize()} identity {result['identity_confidence']:.1%}")
    details.append(f"{result['processing_time_ms']:.0f} ms")
    st.caption(" · ".join(details))


st.set_page_config(page_title="FreshView", page_icon="🍎", layout="wide")
st.title("FreshView")
st.write("Upload one to three views of the same fruit or vegetable. FreshView assesses each photo and combines the accepted set when every view passes.")
st.caption("Supported foods: apple, banana, bitter melon, cucumber, eggplant, orange, papaya, pineapple, and tomato.")
if "vision_models" not in st.session_state and "model_error" not in st.session_state:
    with st.spinner("Loading produce models…"):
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
                st.image(preview(image), caption=f"View {index}: {upload.name}", width="content")

ready = models is not None and bool(images) and len(images) == len(uploads)
if st.button("Assess visible condition", disabled=not ready, type="primary", key="assess"):
    detector, classifier = load_models(banana_baseline=True)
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
for column, result in zip(columns, st.session_state.get("view_results", [])):
    with column:
        show_result(result)

if "view_results" in st.session_state and uploads:
    from src.app_pipeline import combine_results

    combined = combine_results([f.name for f in uploads], st.session_state.view_results)
    if len(uploads) > 1:
        st.markdown("### Combined assessment")
    else:
        st.markdown("### Single-view decision")
    if combined["status"] == "ok":
        assessment = combined["assessment"]
        label = assessment["decision"].replace("_", " ").capitalize()
        view_word = "view" if len(uploads) == 1 else "views"
        st.write(f"**{label}** · {len(uploads)} {view_word}")
        scores = combined["fused"]["fused"]
        st.write(f"Mean scores · Apparently fresh {scores['apparently_fresh']:.1%} · Visible spoilage {scores['visible_spoilage']:.1%}")
        st.caption(f"View disagreement {assessment['disagreement']:.1%} · Provisional uncertainty thresholds")
        if assessment["message"]:
            st.info(assessment["message"])
    else:
        st.info(combined["message"])

if uploads:
    st.button("New assessment", on_click=new_assessment, key="reset")

st.caption(
    "This tool assesses the VISIBLE condition of produce from photographs. "
    "It is not a food-safety test and does not detect contamination, pathogens, "
    "or internal spoilage not visible on the surface."
)