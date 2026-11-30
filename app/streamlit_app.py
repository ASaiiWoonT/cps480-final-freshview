"""
app/streamlit_app.py additions for Day 7
"""
st.title("FreshView — Produce Condition Assessment")
st.caption(
    "This tool assesses the VISIBLE condition of produce from photographs. "
    "It is not a food-safety test and does not detect contamination, pathogens, "
    "or internal spoilage not visible on the surface."
)

if st.button("New assessment"):
    st.session_state.clear()
    st.rerun()

"""Day 1 upload and preview skeleton; no model inference on startup."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.config import load_config
from src.images import read_image

st.set_page_config(page_title="FreshView", page_icon="🍌", layout="wide")
st.title("FreshView")
st.subheader("See your produce from every side")
st.write("Upload one to three photos of the same fruit or vegetable to preview your views.")
st.info("Day 1 preview: condition assessment will be available after model training and integration.")

config = load_config()
maximum = config["multiview"]["maximum_views"]
uploads = st.file_uploader(
    "Choose photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True,
    help="JPEG or PNG, up to 10 MB and 20 megapixels per photo.",
)
if len(uploads) > maximum:
    st.error(f"Choose at most {maximum} photos of the same item. Remove the extra files to continue.")
elif uploads:
    columns = st.columns(len(uploads))
    for number, (column, upload) in enumerate(zip(columns, uploads), start=1):
        with column:
            try:
                image = read_image(upload)
                st.image(image, caption=f"View {number}: {upload.name}", width="stretch")
            except ValueError as error:
                st.error(f"{upload.name}: {error}")
else:
    st.caption("Start with a clear photo, then add other sides of the same item.")

st.button("Assess visible condition", disabled=True)
st.divider()
st.caption("FreshView assesses visible produce condition. It cannot determine food safety or exact shelf life.")

"""
app/streamlit_app.py additions for Day 6.
NEW block to add after the upload section, not a full rewrite.
"""
import streamlit as st
from src.app_pipeline import run_multiview_pipeline

# PLACEHOLDER: swap this import once TM1's real classifier is confirmed working:
# from src.app_pipeline import run_multiview_pipeline
# (currently uses mock_analyze_image internally if you edited app_pipeline.py's import —
#  see Step 2's note)

uploaded_files = st.file_uploader(
    "Upload 1-3 photos of the same produce item",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if st.button("Analyze") and uploaded_files:
    with st.spinner("Analyzing..."):
        result = run_multiview_pipeline(uploaded_files)

    if result["status"] == "error":
        st.error(result["message"])
    else:
        st.subheader(f"Detected: {result['produce_type']}")
        cols = st.columns(len(result["per_view"]))
        for col, view in zip(cols, result["per_view"]):
            with col:
                st.image(view["segmented_image"], caption=view["filename"])
                st.write(f"Fresh: {view['probs']['apparently_fresh']:.2f} | "
                         f"Spoiled: {view['probs']['visible_spoilage']:.2f}")

        st.subheader("Combined result")
        fused = result["fused"]["fused"]
        st.write(f"Apparently fresh: {fused['apparently_fresh']:.2f}")
        st.write(f"Visible spoilage: {fused['visible_spoilage']:.2f}")

        decision = result["assessment"]["decision"]
        if decision == "uncertain":
            st.warning(result["assessment"]["message"])
        elif decision == "apparently_fresh":
            st.success("Apparently fresh")
        else:
            st.error("Visible spoilage detected")