import altair as alt
import pandas as pd
import streamlit as st

from gastrovision.config import DISPLAY_NAMES
from gastrovision.ui import COBALT, INK, MUTED, RULE, STONE, html, load_metrics, note, page_header, pct, section, table

page_header("03", "Model comparison", "HOG + Linear SVM versus MobileNetV2",
            "Both models were trained on the same 70% training split, tuned on the same 15% validation split, "
            "and scored once on the same held-out test images. Every number on this page is read from the "
            "saved evaluation report.")

m = load_metrics()
if not m:
    note("No evaluation report found (<code>reports/metrics.json</code>). Run the notebook first.")
    st.stop()

svm, cnn = m["models"]["svm"], m["models"]["cnn"]
order = [("svm", svm), ("cnn", cnn)]

section("01", "Headline metrics on the test set")
rows, metrics = [], [("Accuracy", "accuracy"), ("Macro precision", "macro_precision"),
                     ("Macro recall", "macro_recall"), ("Macro F1-score", "macro_f1")]
for label, key in metrics:
    vals = [mdl[key] for _, mdl in order]
    best = max(vals)
    rows.append([label] + [f'<span style="color:{COBALT if v == best else INK}">{pct(v, 2)}</span>' for v in vals])
rows += [
    ["Test images", f"{svm['n_test']:,}", f"{cnn['n_test']:,}"],
    ["Input representation", f"{svm['hyperparameters']['n_features']:,} HOG features",
     "224 × 224 RGB pixels"],
    ["Trainable parameters", f"{svm['n_parameters']:,}", f"{cnn['n_parameters']:,}"],
    ["Model file size", f"{svm['model_file_mb']:.2f} MB", f"{cnn['model_file_mb']:.2f} MB"],
    ["Median CPU latency / image", f"{svm['latency_ms_cpu']:.1f} ms", f"{cnn['latency_ms_cpu']:.1f} ms"],
    ["Training time (incl. tuning)", f"{svm['train_seconds'] / 60:.1f} min", f"{cnn['train_seconds'] / 60:.1f} min"],
]
table(["Metric", svm["name"], cnn["name"]], rows, numeric={1, 2})
st.caption("Latency: median single-image forward pass on the training machine's CPU, excluding image decoding. "
           "Model file size is the saved file in models/.")

best_key = "cnn" if cnn["macro_f1"] >= svm["macro_f1"] else "svm"
other_key = "svm" if best_key == "cnn" else "cnn"
gap = (m["models"][best_key]["macro_f1"] - m["models"][other_key]["macro_f1"]) * 100

section("02", "Per-class performance")
metric = st.segmented_control("Per-class metric", ["F1-score", "Precision", "Recall"], default="F1-score",
                              key="pc_metric") or "F1-score"
field = {"F1-score": "f1", "Precision": "precision", "Recall": "recall"}[metric]
recs = []
for key, mdl in order:
    for pc in mdl["per_class"]:
        recs.append({"Class": DISPLAY_NAMES[pc["class"]], "Model": mdl["name"], metric: pc[field]})
df = pd.DataFrame(recs)
chart = (
    alt.Chart(df)
    .mark_bar(height=9)
    .encode(
        y=alt.Y("Class:N", title=None, sort=[DISPLAY_NAMES[p["class"]] for p in cnn["per_class"]]),
        yOffset=alt.YOffset("Model:N", sort=[svm["name"], cnn["name"]]),
        x=alt.X(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=True)),
        color=alt.Color("Model:N", scale=alt.Scale(domain=[svm["name"], cnn["name"]], range=[STONE, COBALT]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Class", "Model", alt.Tooltip(f"{metric}:Q", format=".3f")],
    )
    .properties(height=420)
    .configure_axis(labelColor=INK, titleColor=MUTED, gridColor=RULE, domainColor=RULE, labelFontSize=12)
    .configure_view(strokeWidth=0)
)
st.altair_chart(chart, width="stretch")

section("03", "Where the models agree")
mc = m["mcnemar"]
a, b = m["models"][mc["model_a"]]["name"], m["models"][mc["model_b"]]["name"]
table(["Outcome on a test image", "Images"], [
    ["Both models correct", f"{mc['both_right']:,}"],
    [f"Only {a} correct", f"{mc['a_right_b_wrong']:,}"],
    [f"Only {b} correct", f"{mc['a_wrong_b_right']:,}"],
    ["Both models wrong", f"{mc['both_wrong']:,}"],
], numeric={1})
p = mc["p_value"]
p_txt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
signif = "statistically significant" if p < 0.05 else "not statistically significant"
html(f"""<p class="gv-lead" style="margin-top:1rem">On these {m['test_images']:,} test images,
<b>{m['models'][best_key]['name']}</b> scores {gap:.1f} macro-F1 points above {m['models'][other_key]['name']}.
An exact McNemar test on the images where exactly one model is correct gives {p_txt}, so the difference
in error rates is {signif} at the 5% level.</p>""")
