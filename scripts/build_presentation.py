"""Build the two-slide presentation from the genuine evaluation report.

Usage:  python scripts/build_presentation.py [--url https://...streamlit.app]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

from gastrovision.config import CLASSES, DISPLAY_NAMES, FIGURES_DIR, METRICS_PATH  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default=None)
args = ap.parse_args()

m = json.loads(METRICS_PATH.read_text())
svm, cnn = m["models"]["svm"], m["models"]["cnn"]
d, s = m["dataset"], m["split"]

INK, PAPER, COBALT = RGBColor(0x1C, 0x1D, 0x20), RGBColor(0xF6, 0xF3, 0xED), RGBColor(0x23, 0x46, 0xC4)
MUTED, RULE, LIGHT = RGBColor(0x6E, 0x6B, 0x65), RGBColor(0xD9, 0xD3, 0xC7), RGBColor(0xCF, 0xCA, 0xC0)
SERIF, SANS, MONO = "Georgia", "Calibri", "Consolas"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
W = prs.slide_width


def rect(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def text(slide, x, y, w, h, runs, size=14, font=SANS, color=INK, align=PP_ALIGN.LEFT, spacing=1.1):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, overrides) tuples."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.line_spacing = align, spacing
        for chunk, o in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = chunk
            r.font.size = Pt(o.get("size", size))
            r.font.name = o.get("font", font)
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", color)
        p.space_after = Pt(6)
    return tb


def hline(slide, x, y, w, color=INK, weight=1.0):
    ln = slide.shapes.add_connector(1, x, y, x + w, y)
    ln.line.color.rgb = color
    ln.line.width = Pt(weight)


def pct(v):
    return f"{v * 100:.1f}%"


blank = prs.slide_layouts[6]

# ------------------------------------------------------------------ slide 1
s1 = prs.slides.add_slide(blank)
rect(s1, 0, 0, W, prs.slide_height, PAPER)
rect(s1, 0, 0, Inches(5.1), prs.slide_height, INK)
text(s1, Inches(0.6), Inches(0.6), Inches(4.2), Inches(0.4), "GASTROVISION AI  ·  1 / 2", size=11, font=MONO,
     color=RGBColor(0x8F, 0xA6, 0xF2))
text(s1, Inches(0.6), Inches(1.2), Inches(4.2), Inches(2.6),
     "Classifying gastrointestinal endoscopy images", size=34, font=SERIF, color=PAPER, spacing=1.0)
text(s1, Inches(0.6), Inches(3.9), Inches(4.0), Inches(2.0), [
    "Can a classical feature-based classifier and a compact deep network separate the eight Kvasir v2 "
    "categories on images they have never seen?",
], size=14, color=LIGHT)
text(s1, Inches(0.6), Inches(6.55), Inches(4.2), Inches(0.5),
     "Research prototype · not a medical diagnostic tool", size=10, font=MONO, color=RGBColor(0xA9, 0xA4, 0x9A))

X0 = Inches(5.7)
text(s1, X0, Inches(0.6), Inches(7), Inches(0.4), "DATA", size=11, font=MONO, color=COBALT)
hline(s1, X0, Inches(0.95), Inches(7.0))
text(s1, X0, Inches(1.1), Inches(7.0), Inches(1.3), [
    [(f"{d['total_images']:,} images, {len(CLASSES)} balanced classes. ", {"bold": True}),
     ("Full labelled Kvasir v2 (Simula / Vestre Viken). Audited with SHA-256 and perceptual hashes: "
      f"{d['near_duplicate_pairs']} linked duplicate pairs ({d['exact_duplicate_pairs']} byte-identical); "
      f"each duplicate group kept inside one split to prevent leakage.", {})],
    [("Split (stratified, seed 42): ", {"bold": True}),
     (f"{sum(s['train'].values()):,} train · {sum(s['val'].values()):,} validation · "
      f"{sum(s['test'].values()):,} test.", {})],
], size=13)
groups = {"Anatomical landmarks": ["normal-cecum", "normal-pylorus", "normal-z-line"],
          "Pathological findings": ["esophagitis", "polyps", "ulcerative-colitis"],
          "Polyp removal": ["dyed-lifted-polyps", "dyed-resection-margins"]}
for k, (g, cls) in enumerate(groups.items()):
    x = X0 + Inches(2.4) * k
    text(s1, x, Inches(2.75), Inches(2.25), Inches(1.2),
         [[(g, {"bold": True, "size": 11})]] + [DISPLAY_NAMES[c] for c in cls], size=11, color=INK, spacing=1.0)

text(s1, X0, Inches(4.05), Inches(7), Inches(0.4), "TWO MODELS, ONE PROTOCOL", size=11, font=MONO, color=COBALT)
hline(s1, X0, Inches(4.4), Inches(7.0))
hp_s, hp_c = svm["hyperparameters"], cnn["hyperparameters"]
cols = [
    ("Model 1 · Traditional ML", "HOG + Linear SVM",
     f"Grayscale 128 × 128 → HOG ({hp_s['n_features']:,} features, {hp_s['pixels_per_cell']} px cells) → "
     f"standardise → LinearSVC (C = {hp_s['C']:g}). Cell size and C tuned on validation."),
    ("Model 2 · Deep learning", "MobileNetV2 transfer learning",
     f"ImageNet-pretrained, new 8-class head, full fine-tuning on Apple MPS. Learning rate {hp_c['lr']:g} and "
     f"epoch {hp_c['epoch']} selected on validation macro-F1."),
]
for k, (lab, title, body) in enumerate(cols):
    x = X0 + Inches(3.6) * k
    text(s1, x, Inches(4.6), Inches(3.3), Inches(2.2), [
        [(lab.upper(), {"font": MONO, "size": 10, "color": MUTED})],
        [(title, {"font": SERIF, "size": 18})],
        [(body, {"size": 12})],
    ], size=12)
text(s1, X0, Inches(6.55), Inches(7.0), Inches(0.5),
     "Both trained on the same split and evaluated once on the identical held-out test images.",
     size=12, color=MUTED)

# ------------------------------------------------------------------ slide 2
s2 = prs.slides.add_slide(blank)
rect(s2, 0, 0, W, prs.slide_height, PAPER)
text(s2, Inches(0.6), Inches(0.5), Inches(8), Inches(0.4), "GASTROVISION AI  ·  2 / 2", size=11, font=MONO,
     color=COBALT)
text(s2, Inches(0.6), Inches(0.9), Inches(7.4), Inches(1.0),
     f"Results on {m['test_images']:,} unseen test images", size=30, font=SERIF)

# metrics table
rows = [("Metric", svm["name"], cnn["name"])] + [
    (lab, pct(svm[k]), pct(cnn[k])) for lab, k in
    [("Accuracy", "accuracy"), ("Macro precision", "macro_precision"), ("Macro recall", "macro_recall"),
     ("Macro F1-score", "macro_f1")]
] + [("CPU latency / image", f"{svm['latency_ms_cpu']:.1f} ms", f"{cnn['latency_ms_cpu']:.1f} ms"),
     ("Model file", f"{svm['model_file_mb']:.1f} MB", f"{cnn['model_file_mb']:.1f} MB")]
y = Inches(2.05)
colx = [Inches(0.6), Inches(3.35), Inches(5.6)]
colw = [Inches(2.7), Inches(2.2), Inches(2.2)]
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        best = (0 < i <= 4 and j > 0 and
                val == max(row[1], row[2], key=lambda v: float(v.rstrip("%"))))
        text(s2, colx[j], y, colw[j], Inches(0.4), val,
             size=10 if i == 0 else 15, font=MONO if (i == 0 or j > 0) else SANS,
             color=MUTED if i == 0 else (COBALT if best else INK),
             align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT)
    y += Inches(0.42 if i == 0 else 0.5)
    hline(s2, Inches(0.6), y - Inches(0.08), Inches(7.2), INK if i == 0 else RULE, 1.0 if i == 0 else 0.75)

best, worse = (cnn, svm) if cnn["macro_f1"] >= svm["macro_f1"] else (svm, cnn)
weak = min(best["per_class"], key=lambda r: r["f1"])
mc = m["mcnemar"]
p_txt = "p < 0.001" if mc["p_value"] < 0.001 else f"p = {mc['p_value']:.3f}"
text(s2, Inches(0.6), Inches(5.55), Inches(7.2), Inches(1.4), [
    [("Takeaways  ", {"bold": True}),
     (f"{best['name']} leads by {(best['macro_f1'] - worse['macro_f1']) * 100:.1f} macro-F1 points "
      f"(exact McNemar {p_txt}). Its weakest class is {DISPLAY_NAMES[weak['class']]} "
      f"(F1 {weak['f1']:.2f}). Outputs are research classifications, not diagnoses.", {})],
], size=12)
live = args.url or "Live app: URL pending deployment"
text(s2, Inches(0.6), Inches(6.85), Inches(7.2), Inches(0.4),
     live if not args.url else f"Live app: {args.url}", size=11, font=MONO, color=COBALT)

cm_png = FIGURES_DIR / f"confusion_{'cnn' if best is cnn else 'svm'}.png"
pic = s2.shapes.add_picture(str(cm_png), Inches(8.15), Inches(1.0), height=Inches(5.6))
if pic.width > Inches(4.9):
    ratio = Inches(4.9) / pic.width
    pic.width, pic.height = Inches(4.9), Emu(int(pic.height * ratio))
text(s2, Inches(8.15), pic.top + pic.height + Inches(0.12), Inches(4.9), Inches(0.5),
     f"Confusion matrix, {best['name']}, test set (counts).", size=10, color=MUTED)

out = ROOT / "presentation" / "GastroVision_AI_presentation.pptx"
out.parent.mkdir(exist_ok=True)
prs.save(out)
print("Wrote", out)
