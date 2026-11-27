import streamlit as st

from gastrovision.config import CLASS_GROUPS, CLASSES, DISPLAY_NAMES
from gastrovision.ui import eyebrow, html, load_metrics, note, pct, section, stats, table

m = load_metrics()

html(f"""
<div class="gv-hero gv-rise">
  {eyebrow("Research prototype · Kvasir v2 · Eight classes", "GastroVision AI")}
  <h1>Classifying gastrointestinal endoscopy images.</h1>
  <p>A comparison of two machine learning approaches on the full, public Kvasir v2 dataset:
  hand-crafted HOG features with a Linear SVM, and a MobileNetV2 network fine-tuned by transfer learning.
  Both are trained on the same split and scored on the same unseen test images.</p>
</div>
""")

if m:
    cnn, svm = m["models"]["cnn"], m["models"]["svm"]
    stats([
        (f"{m['dataset']['total_images']:,}", "Labelled images", False),
        (str(len(m["classes"])), "Classes", False),
        (f"{m['test_images']:,}", "Held-out test images", False),
        (pct(cnn["macro_f1"]), "MobileNetV2 macro-F1", True),
        (pct(svm["macro_f1"]), "HOG + SVM macro-F1", False),
    ])
else:
    note("Evaluation results have not been generated yet. Run the notebook to train and evaluate the models.")

c1, c2 = st.columns(2, gap="medium")
with c1:
    st.page_link("app_pages/analyze.py", label="Analyze an image", icon=":material/arrow_forward:")
with c2:
    st.page_link("app_pages/results.py", label="See the test results", icon=":material/arrow_forward:")

section("01", "Why this problem")
html("""<p class="gv-lead">Endoscopy produces large volumes of images that clinicians inspect frame by frame.
Automatic recognition of anatomical landmarks and common findings could help with reporting, quality
assurance and teaching. This project asks a narrower, measurable question: <em>how well do a classical
feature-based classifier and a compact deep network separate the eight Kvasir categories when evaluated
honestly on images they have never seen?</em></p>""")

section("02", "Method in four steps")
html("""
<div class="gv-steps gv-rise gv-d2">
  <div class="gv-step"><div class="n">01</div><h4>Audit the data</h4>
    <p>Verify the 8 × 1,000 images, hash every file and flag exact and near-duplicate frames.</p></div>
  <div class="gv-step"><div class="n">02</div><h4>Split without leakage</h4>
    <p>Stratified 70 / 15 / 15 split by duplicate group, so similar frames never cross splits.</p></div>
  <div class="gv-step"><div class="n">03</div><h4>Train two models</h4>
    <p>HOG + Linear SVM and MobileNetV2. Hyperparameters chosen on the validation split only.</p></div>
  <div class="gv-step"><div class="n">04</div><h4>Test once</h4>
    <p>Both models scored on the identical held-out test set: accuracy, macro precision, recall and F1.</p></div>
</div>
""")

section("03", "The eight categories")
counts = m["dataset"]["per_class"] if m else {}
rows = [[DISPLAY_NAMES[c], CLASS_GROUPS[c], f"<code>{c}</code>", f"{counts[c]:,}" if c in counts else "—"]
        for c in CLASSES]
table(["Class", "Type", "Folder", "Images"], rows, numeric={3})

note("<b>Research use only.</b> Predictions shown in this application are research classifications produced "
     "by experimental models. They are not medical diagnoses and must not be used for clinical decisions.")
