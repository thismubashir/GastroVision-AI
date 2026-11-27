import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from gastrovision.config import CLASSES, DISPLAY_NAMES, REPORTS_DIR
from gastrovision.ui import COBALT, INK, MUTED, RULE, STONE, load_metrics, note, page_header, pct, section, stats, table

page_header("04", "Results", "Test-set results",
            "Genuine scores from a single evaluation of each trained model on the held-out test split. "
            "Model selection used only the validation split.")

m = load_metrics()
if not m:
    note("No evaluation report found (<code>reports/metrics.json</code>). Run the notebook first.")
    st.stop()

names = {k: v["name"] for k, v in m["models"].items()}
key = st.segmented_control("Model", list(names), format_func=names.get, default="cnn", key="res_model") or "cnn"
mdl = m["models"][key]

stats([
    (pct(mdl["accuracy"]), "Accuracy", True),
    (pct(mdl["macro_precision"]), "Macro precision", False),
    (pct(mdl["macro_recall"]), "Macro recall", False),
    (pct(mdl["macro_f1"]), "Macro F1-score", False),
    (f"{mdl['n_test']:,}", "Test images", False),
])

section("01", "Confusion matrix")
mode = st.radio("Cell values", ["Counts", "Row-normalised (recall)"], horizontal=True, key="cm_mode")
cm = np.array(mdl["confusion_matrix"])
norm = cm / cm.sum(1, keepdims=True)
labels = [DISPLAY_NAMES[c] for c in CLASSES]
cells = pd.DataFrame([
    {"True class": labels[i], "Predicted class": labels[j], "Count": int(cm[i, j]), "Share": float(norm[i, j])}
    for i in range(len(labels)) for j in range(len(labels))
])
value = "Count" if mode == "Counts" else "Share"
fmt = "d" if value == "Count" else ".0%"
base = alt.Chart(cells).encode(
    x=alt.X("Predicted class:N", sort=labels, axis=alt.Axis(labelAngle=-35, orient="bottom")),
    y=alt.Y("True class:N", sort=labels),
)
heat = base.mark_rect(stroke="#F6F3ED", strokeWidth=1.5).encode(
    color=alt.Color("Share:Q", scale=alt.Scale(range=["#F1EEE7", COBALT], domain=[0, 1]), legend=None),
    tooltip=["True class", "Predicted class", "Count", alt.Tooltip("Share:Q", format=".1%")],
)
text = base.mark_text(fontSize=12).encode(
    text=alt.Text(f"{value}:Q", format=fmt),
    color=alt.condition(alt.datum.Share > 0.55, alt.value("#FFFFFF"), alt.value(INK)),
)
chart = ((heat + text).properties(height=460)
         .configure_axis(labelColor=INK, titleColor=MUTED, domainColor=RULE, labelFontSize=12, labelLimit=200)
         .configure_view(strokeWidth=0))
st.altair_chart(chart, width="stretch")
st.caption("Rows are true classes, columns are predicted classes. Off-diagonal cells are errors.")

section("02", "Per-class performance")
rows = [[DISPLAY_NAMES[p["class"]], f"{p['precision']:.3f}", f"{p['recall']:.3f}", f"{p['f1']:.3f}",
         str(p["support"])] for p in mdl["per_class"]]
table(["Class", "Precision", "Recall", "F1-score", "Support"], rows, numeric={1, 2, 3, 4})

section("03", "Hyperparameter selection on the validation split")
if key == "svm":
    hp = mdl["hyperparameters"]
    st.markdown(f"Selected: **{hp['pixels_per_cell']} × {hp['pixels_per_cell']} px cells**, "
                f"**C = {hp['C']:g}** ({hp['n_features']:,} HOG features).")
    s = pd.DataFrame(m["svm_search"])
    table(["Cell size", "Features", "C", "Val. accuracy", "Val. macro-F1"],
          [[f"{r.pixels_per_cell} px", f"{r.n_features:,}", f"{r.C:g}", f"{r.val_accuracy:.4f}",
            f"{r.val_macro_f1:.4f}"] for r in s.itertuples()], numeric={1, 2, 3, 4},
          best_row=int(s["val_macro_f1"].idxmax()))
else:
    hp = mdl["hyperparameters"]
    st.markdown(f"Selected: **learning rate {hp['lr']:g}**, checkpoint from **epoch {hp['epoch']}** "
                f"of {hp['epochs']} (best validation macro-F1).")
    h = pd.DataFrame(m["cnn_history"])
    h["Learning rate"] = h["lr"].map(lambda x: f"lr = {x:g}")
    lrs = sorted(h["Learning rate"].unique())
    line = (
        alt.Chart(h).mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("epoch:O", title="Epoch", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("val_macro_f1:Q", title="Validation macro-F1", scale=alt.Scale(zero=False),
                    axis=alt.Axis(format="%")),
            color=alt.Color("Learning rate:N", scale=alt.Scale(domain=lrs, range=[COBALT, STONE][:len(lrs)]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Learning rate", "epoch", alt.Tooltip("val_macro_f1:Q", format=".4f"),
                     alt.Tooltip("train_loss:Q", format=".4f")],
        )
        .properties(height=300)
        .configure_axis(labelColor=INK, titleColor=MUTED, gridColor=RULE, domainColor=RULE)
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(line, width="stretch")

section("04", "Download the reports")
d1, d2, d3 = st.columns(3)
d1.download_button("metrics.json", json.dumps(m, indent=2), file_name="metrics.json",
                   mime="application/json", icon=":material/download:", width="stretch")
pred_path = REPORTS_DIR / "test_predictions.csv"
if pred_path.exists():
    d2.download_button("test_predictions.csv", pred_path.read_bytes(), file_name="test_predictions.csv",
                       mime="text/csv", icon=":material/download:", width="stretch")
pc_path = REPORTS_DIR / f"per_class_{key}.csv"
if pc_path.exists():
    d3.download_button(f"per_class_{key}.csv", pc_path.read_bytes(), file_name=pc_path.name,
                       mime="text/csv", icon=":material/download:", width="stretch")
