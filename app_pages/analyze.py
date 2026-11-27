import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from gastrovision.config import CLASSES, DISPLAY_NAMES
from gastrovision.inference import classify, load_models, models_available
from gastrovision.ui import bars, html, load_metrics, note, page_header

page_header("02", "Analyze", "Classify an endoscopy image",
            "Upload a single JPG or PNG frame from a gastrointestinal endoscopy. Both trained models run on CPU "
            "and return one of the eight Kvasir categories.")

note("<b>Research classification, not a diagnosis.</b> The models only know the eight Kvasir categories, so "
     "every image, including non-endoscopic ones, is forced into one of them. Do not use these outputs for "
     "clinical decisions.")


@st.cache_resource(show_spinner="Loading trained models…")
def get_models():
    return load_models()


if not models_available():
    st.error("Trained model files were not found in `models/`. Run the training notebook first.")
    st.stop()

c_up, c_opt = st.columns([3, 2], gap="large", vertical_alignment="bottom")
with c_up:
    upload = st.file_uploader("Endoscopy image", type=["jpg", "jpeg", "png"],
                              help="One image, up to 10 MB. Processed in memory and not stored.")
with c_opt:
    choice = st.segmented_control("Models", ["Both", "MobileNetV2", "HOG + SVM"], default="Both",
                                  selection_mode="single", key="model_choice") or "Both"

if upload is None:
    html('<p style="color:#6E6B65;margin-top:1.5rem">No image selected yet. Kvasir v2 images can be obtained '
         'from the official dataset page at <a href="https://datasets.simula.no/kvasir/">datasets.simula.no/kvasir</a>.</p>')
    st.stop()

try:
    with Image.open(upload) as probe:
        probe.verify()
    upload.seek(0)
    with st.spinner("Classifying…"):
        res = classify(get_models(), upload)
except (UnidentifiedImageError, OSError, ValueError):
    st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
    st.stop()

upload.seek(0)
original = Image.open(upload)
left, right = st.columns([5, 6], gap="large")
with left:
    st.image(original, width="stretch")
    st.caption(f"{upload.name} · {original.width} × {original.height} px · resized to 224 × 224 for both models")


def cnn_block():
    probs = res["cnn"]["probs"]
    order = np.argsort(probs)[::-1]
    top = order[0]
    items = [(DISPLAY_NAMES[CLASSES[i]], float(probs[i]), f"{probs[i] * 100:.1f}%") for i in order]
    html(f"""<div class="gv-pred gv-rise"><div class="model">MobileNetV2 · transfer learning</div>
      <div class="label">{DISPLAY_NAMES[CLASSES[top]]}</div>
      <div class="meta">Softmax probability {probs[top] * 100:.1f}% · all eight classes below</div>
      {bars(items)}</div>""")


def svm_block():
    scores = res["svm"]["scores"]
    order = np.argsort(scores)[::-1]
    lo, hi = float(scores.min()), float(scores.max())
    span = (hi - lo) or 1.0
    items = [(DISPLAY_NAMES[CLASSES[i]], (float(scores[i]) - lo) / span, f"{scores[i]:+.2f}") for i in order]
    html(f"""<div class="gv-pred gv-rise gv-d1"><div class="model">HOG features · Linear SVM</div>
      <div class="label">{DISPLAY_NAMES[CLASSES[order[0]]]}</div>
      <div class="meta">Decision scores (one-vs-rest margins, not probabilities); higher means more likely</div>
      {bars(items)}</div>""")


with right:
    if choice in ("Both", "MobileNetV2"):
        cnn_block()
    if choice in ("Both", "HOG + SVM"):
        svm_block()
    if choice == "Both":
        same = res["cnn"]["label"] == res["svm"]["label"]
        msg = "Both models assign the same category."
        if not same:
            msg = "The models disagree."
            m = load_metrics()
            if m:
                acc = {k: v["accuracy"] for k, v in m["models"].items()}
                best = max(acc, key=acc.get)
                msg += (f" On the held-out test set, {m['models'][best]['name']} had the higher accuracy "
                        f"({acc[best] * 100:.1f}%); see Model Comparison.")
        st.caption(msg)
