"""
UC-Vision: web interface for endoscopic Mayo subscore estimation.

Upload one or more colonoscopy frames; for each image the app reports the
Mayo endoscopic subscore (0-3), a continuous severity estimate, the class
probabilities, and a Grad-CAM activation map highlighting the regions that
drove the score up.

Run from the UC_Vision_AI folder:
    .venv\\Scripts\\streamlit.exe run app/app.py

Research prototype, not a medical device.
"""

from io import BytesIO
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gradcam import MayoPredictor, overlay_red, DEFAULT_MODELS   # noqa: E402
from train_ordinal import MODEL_DIR                                # noqa: E402

MODES = {
    "Ensemble (6 models)": DEFAULT_MODELS,
    "Fast (1 model)": ["ordinal_seed2_best_model.pth"],
}
GRADES = {
    0: ("Normal or inactive disease", "green"),
    1: ("Mild activity: erythema, decreased vascular pattern", "yellow"),
    2: ("Moderate activity: marked erythema, erosions, friability", "orange"),
    3: ("Severe activity: ulceration, spontaneous bleeding", "red"),
}
GRADE_COLORS = ["#2F7D4F", "#B7791F", "#C2541B", "#B42318"]

st.set_page_config(page_title="UC-Vision | Mayo score", page_icon=":material/biotech:", layout="wide")


@st.cache_resource(show_spinner="Loading models…")
def load_predictor(names):
    return MayoPredictor([n for n in names if (MODEL_DIR / n).exists()])


@st.cache_data(show_spinner=False, max_entries=200)
def predict_bytes(data, names):
    """Cached per image and model set, so moving the slider does not rerun the models."""
    return load_predictor(names).predict(Image.open(BytesIO(data)))


def probability_chart(probs):
    # The percentage sits in the axis label, so it stays readable in light and dark themes
    df = pd.DataFrame({"Grade": [f"Mayo {k} · {float(p):.0%}" for k, p in enumerate(probs)],
                       "Probability": [float(p) for p in probs]})
    return alt.Chart(df).mark_bar(cornerRadiusEnd=3, height=14).encode(
        y=alt.Y("Grade:N", sort=None, title=None, axis=alt.Axis(labelFontSize=13, labelPadding=8)),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", values=[0, 0.5, 1], grid=False), title=None),
        color=alt.Color("Grade:N", scale=alt.Scale(range=GRADE_COLORS), legend=None),
        tooltip=[alt.Tooltip("Grade:N"), alt.Tooltip("Probability:Q", format=".1%")],
    ).properties(height=140)


# ----- Sidebar: method and limitations -----
with st.sidebar:
    st.subheader("About", icon=":material/info:")
    st.markdown(
        "Image-level classifier for the **Mayo endoscopic subscore** in ulcerative colitis, "
        "trained on the public LIMUC dataset (11,276 images, 564 patients)."
    )
    st.markdown("**Test set performance** (1,686 images, 86 unseen patients)")
    st.table(pd.DataFrame(
        {"Metric": ["Macro-F1", "Balanced accuracy", "Quadratic weighted kappa"],
         "Value": ["0.761", "0.774", "0.880"]}
    ), hide_index=True)
    st.markdown("**How to read the map**")
    st.caption(
        "Red marks the regions that increased the predicted score (Grad-CAM on the expected "
        "grade). Its strength also scales with the estimated severity, so normal mucosa stays "
        "almost uncoloured. It indicates what influenced the model; it is not a lesion segmentation."
    )
    st.markdown("**Limitations**")
    st.caption(
        "Single-centre training data. Performance may drop on images from other endoscopes "
        "or acquisition settings. Most remaining errors are between adjacent grades."
    )

# ----- Header and controls -----
st.title("Endoscopic Mayo score")
st.caption(
    "Ulcerative colitis · Mayo endoscopic subscore (0–3) with activation maps · "
    ":material/lock: images are processed locally and are not stored · "
    "**Research use only, not a medical device.**"
)

with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    mode = st.segmented_control("Model", list(MODES), default=list(MODES)[0], required=True, width="content")
    opacity = st.slider("Map intensity", 0.2, 1.0, 0.65, 0.05, width=260)

names = tuple(MODES[mode])
missing = [n for n in names if not (MODEL_DIR / n).exists()]
if len(missing) == len(names):
    st.error(f"No model weights found in {MODEL_DIR}. Copy the .pth files into models/.",
             icon=":material/error:")
    st.stop()
if missing:
    st.warning("Missing weights, skipped: " + ", ".join(missing), icon=":material/warning:")

files = st.file_uploader(
    "Endoscopic images",
    type=["bmp", "png", "jpg", "jpeg", "tif", "tiff"],
    accept_multiple_files=True,
    help="White-light colonoscopy frames. Several images from one examination can be analysed together.",
)
if not files:
    st.caption("Supported formats: BMP, PNG, JPEG, TIFF.")
    st.stop()

progress = st.progress(0.0, text="Analysing…")
results = []
for i, f in enumerate(files):
    data = f.getvalue()
    results.append((f.name, data, predict_bytes(data, names)))
    progress.progress((i + 1) / len(files), text=f"Analysing image {i + 1} of {len(files)}")
progress.empty()

table = pd.DataFrame([
    {"Image": name, "Mayo": r["mayo"], "Estimate": r["expected"],
     **{f"P(Mayo {k})": round(100 * float(p), 1) for k, p in enumerate(r["probs"])}}
    for name, _, r in results
])

# ----- Summary -----
if len(results) > 1:
    st.subheader("Summary")
    worst = int(table["Mayo"].max())
    with st.container(horizontal=True):
        st.metric("Images analysed", len(results), border=True)
        st.metric("Highest score", f"Mayo {worst}", border=True,
                  help="The endoscopic Mayo subscore reports the most severe finding observed.")
        st.metric("Mean estimate", f"{table['Estimate'].mean():.2f} / 3", border=True)

st.dataframe(
    table,
    hide_index=True,
    column_config={
        "Mayo": st.column_config.NumberColumn("Mayo", format="%d"),
        "Estimate": st.column_config.NumberColumn("Estimate", format="%.2f",
                                                  help="Expected grade, sum of k × P(Mayo k)"),
        **{f"P(Mayo {k})": st.column_config.ProgressColumn(f"P(Mayo {k})", min_value=0.0, max_value=100.0,
                                                           format="%.0f%%") for k in range(4)},
    },
    alt="Predicted Mayo score and class probabilities for each uploaded image",
)
st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                   file_name="mayo_predictions.csv", mime="text/csv", icon=":material/download:")

# ----- Per-image detail -----
st.subheader("Images")
for name, data, r in results:
    image = Image.open(BytesIO(data)).convert("RGB")
    description, color = GRADES[r["mayo"]]
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{name}**")
            st.badge(f"Mayo {r['mayo']}", color=color)
        c1, c2, c3 = st.columns([1, 1, 0.95], gap="medium")
        c1.image(image, caption="Original", width="stretch", alt=f"Endoscopic image {name}")
        c2.image(overlay_red(image, r["cam"], r["expected"], max_alpha=opacity),
                 caption="Activation map (Grad-CAM)", width="stretch",
                 alt=f"Activation map overlaid on {name}")
        with c3:
            with st.container(horizontal=True):
                st.metric("Mayo score", r["mayo"])
                st.metric("Estimate", f"{r['expected']:.2f}", help="Continuous severity on the 0–3 scale")
            st.caption(description)
            st.altair_chart(probability_chart(r["probs"]), width="stretch")
            if r["mayo"] != r["mayo_argmax"]:
                st.caption(f"Most probable class is Mayo {r['mayo_argmax']}; the reported score uses "
                           "ordinal decision thresholds tuned on the validation set.")
