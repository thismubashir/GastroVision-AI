import streamlit as st

from gastrovision.config import CLASSES, DATASET_HOME, DISPLAY_NAMES
from gastrovision.ui import html, load_metrics, note, page_header, section, table

page_header("05", "About", "Dataset, methodology and limitations",
            "How the data was audited and split, how each model was built, and what the results can and "
            "cannot tell you.")

m = load_metrics()

section("01", "Dataset")
html(f"""<p>The project uses the complete labelled <b>Kvasir v2</b> dataset released by Simula Research
Laboratory and Vestre Viken Health Trust (Norway): 8,000 endoscopic JPEG images in eight classes of 1,000 each,
annotated by experienced endoscopists. Image resolution varies between frames (see the audit below).
Source: <a href="{DATASET_HOME}">{DATASET_HOME}</a>.</p>
<p style="color:#6E6B65;font-size:.92rem">Pogorelov K. et al. <em>KVASIR: A Multi-Class Image Dataset for
Computer Aided Gastrointestinal Disease Detection.</em> Proceedings of the 8th ACM Multimedia Systems
Conference (MMSys), 2017, pp. 164–169. The dataset is provided for research and educational use; the images
themselves are not redistributed with this application.</p>""")

if m:
    d = m["dataset"]
    r = d["duplicate_rule"]
    section("02", "Data audit and leakage control")
    html(f"""<p>Every file was hashed with SHA-256 (byte-identical copies) and with two 64-bit perceptual hashes
(pHash of the whole frame and of its central 60%, which ignores the black border and the scope-position overlay
present on many frames). Candidate pairs were reviewed visually, and a deliberately conservative rule was
chosen, because grouping two unrelated images is harmless while a missed duplicate leaks: two images are linked
when they are byte-identical, when both hashes are at most <b>{r['joint_max']} bits</b> apart, or when the
whole-frame hash is at most <b>{r['frame_max']}</b> and the central-crop hash at most <b>{r['center_max']} bits</b>
apart.</p>""")
    table(["Audit check", "Result"], [
        ["Images found", f"{d['total_images']:,} in {len(d['per_class'])} classes"],
        ["Images per class", ", ".join(sorted({str(v) for v in d["per_class"].values()}))],
        ["Image size range", f"width {d['min_resolution'][0]}–{d['max_resolution'][0]} px, "
                             f"height {d['min_resolution'][1]}–{d['max_resolution'][1]} px"],
        ["Byte-identical duplicate pairs", f"{d['exact_duplicate_pairs']:,}"],
        ["Linked duplicate pairs (incl. exact)", f"{d['near_duplicate_pairs']:,}"],
        ["Linked pairs across different labels", f"{d['cross_class_pairs']:,}"],
        ["Byte-identical images with conflicting labels", f"{d['label_conflict_images']:,}"],
        ["Duplicate groups with more than one image", f"{d['multi_image_groups']:,} "
                                                       f"({d['images_in_multi_groups']:,} images)"],
    ], numeric={1})
    html("""<p>Each group of near-duplicates was assigned to exactly one split, and the split was stratified by
class at group level with a fixed random seed (42). All images are kept, with their original labels; the full
manifest with hashes and split assignment is saved as <code>data/manifest.csv</code>.</p>""")
    s = m["split"]
    table(["Class", "Train", "Validation", "Test"],
          [[DISPLAY_NAMES[c], str(s["train"][c]), str(s["val"][c]), str(s["test"][c])] for c in CLASSES]
          + [["<b>Total</b>", f"<b>{sum(s['train'].values()):,}</b>", f"<b>{sum(s['val'].values()):,}</b>",
              f"<b>{sum(s['test'].values()):,}</b>"]],
          numeric={1, 2, 3})

section("03", "Methodology")
html("""
<p><b>Shared preprocessing.</b> Each image is decoded as RGB (EXIF orientation applied) and resized to
224 × 224 pixels with bilinear filtering. The same function runs during training and in this web application.</p>
<p><b>Model 1 — HOG + Linear SVM.</b> The 224 × 224 image is converted to grayscale and resized to
128 × 128. Histogram of Oriented Gradients features (9 orientations, 2 × 2 cell blocks, L2-Hys normalisation)
are standardised and classified by a one-vs-rest Linear SVM. Cell size and the regularisation strength C were
chosen by grid search on the validation split.</p>
<p><b>Model 2 — MobileNetV2.</b> An ImageNet-pretrained MobileNetV2 (torchvision) with its classifier replaced by
dropout and an eight-way linear layer. The whole network is fine-tuned with AdamW, a one-cycle learning-rate
schedule, label smoothing and light augmentation (random crops, flips, small rotations, brightness and contrast;
no hue changes because dye colour is informative). The learning rate and the epoch checkpoint were selected by
validation macro-F1. Training ran on Apple Silicon (MPS).</p>
<p><b>Evaluation.</b> After selection, each model was evaluated once on the identical held-out test split:
accuracy, macro-averaged precision, recall and F1, confusion matrices, per-class scores and an exact McNemar
test comparing the two models' errors.</p>
""")

section("04", "Limitations")
html("""
<ul>
<li>All images come from a single Norwegian hospital system. Performance on other endoscopes, centres or
patient populations is unknown and may be lower.</li>
<li>Kvasir classes are balanced (1,000 each); real-world prevalence is not, so precision in practice would differ.</li>
<li>Some classes are intrinsically close, for example <em>normal Z-line</em> versus mild <em>esophagitis</em>, and
<em>dyed lifted polyps</em> versus <em>dyed resection margins</em>. Label noise between such classes is possible.</li>
<li>The models always choose one of eight classes. They cannot say "none of these", and they have not been
calibrated or validated for out-of-distribution images.</li>
<li>SVM decision scores are margins, not probabilities. The MobileNetV2 softmax output is not a calibrated
measure of clinical certainty.</li>
<li>This is an educational research prototype. It has no regulatory approval and must not be used for
diagnosis or treatment decisions.</li>
</ul>
""")
note("<b>Privacy.</b> Uploaded images are processed in memory for the current session only and are not stored.")

section("05", "Technology")
html("""<p>Python · PyTorch and torchvision (MobileNetV2) · scikit-learn (Linear SVM) · scikit-image (HOG) ·
Streamlit (web application) · Altair (charts) · deployed on Streamlit Community Cloud.</p>""")
