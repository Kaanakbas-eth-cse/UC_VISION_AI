"""
=====================================================================
UC-VISION AI - APPLICATION WEB (Streamlit)
=====================================================================

On dépose une ou plusieurs images d'endoscopie : l'application donne
le score de Mayo endoscopique (0 à 3), une estimation continue, les
probabilités, et une carte de chaleur (Grad-CAM) qui marque en rouge
les zones qui ont fait monter le score.

Lancement (depuis le dossier UC_Vision_AI) :
  .venv\\Scripts\\streamlit run app/app.py

Prototype de recherche : PAS un dispositif médical.
"""

from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gradcam import MayoPredictor, overlay_red, DEFAULT_MODELS   # noqa: E402
from train_ordinal import MODEL_DIR                                # noqa: E402

MODES = {
    "Ensemble complet (6 modèles, recommandé)": DEFAULT_MODELS,
    "Rapide (1 modèle DenseNet)": ["ordinal_seed2_best_model.pth"],
}
DESCRIPTIONS = {
    0: "Normal ou maladie inactive",
    1: "Activité légère (érythème, trame vasculaire diminuée)",
    2: "Activité modérée (érythème franc, érosions, friabilité)",
    3: "Activité sévère (ulcérations, saignement spontané)",
}

st.set_page_config(page_title="UC-Vision AI : score de Mayo", page_icon="🔬", layout="wide")


@st.cache_resource(show_spinner="Chargement des modèles…")
def load_predictor(names):
    return MayoPredictor([n for n in names if (MODEL_DIR / n).exists()])


@st.cache_data(show_spinner=False, max_entries=200)
def predict_bytes(data, names):
    """Prédiction mise en cache : changer l'opacité ne relance pas les modèles."""
    return load_predictor(names).predict(Image.open(BytesIO(data)))


# ----- Barre latérale -----
st.sidebar.title("Réglages")
mode = st.sidebar.radio("Modèles", list(MODES))
names = tuple(MODES[mode])
missing = [n for n in names if not (MODEL_DIR / n).exists()]
if len(missing) == len(names):
    st.error(f"Aucun modèle trouvé dans {MODEL_DIR}. Place les fichiers .pth dans models/.")
    st.stop()
if missing:
    st.sidebar.warning("Modèles absents, ignorés : " + ", ".join(missing))
opacity = st.sidebar.slider("Intensité du rouge", 0.2, 1.0, 0.65, 0.05)
st.sidebar.markdown(
    "**Lecture de la carte :** le rouge montre les zones qui ont fait **monter** le score "
    "selon le modèle. Son intensité suit aussi la sévérité estimée : une muqueuse jugée "
    "saine reste presque sans rouge. Ce n'est pas une segmentation précise des lésions."
)

# ----- Page principale -----
st.title("🔬 UC-Vision AI : score de Mayo endoscopique")
st.caption(
    "Rectocolite hémorragique · modèles entraînés sur LIMUC · test officiel : "
    "macro-F1 0.761, QWK 0.880 (ensemble de 6 modèles)"
)
st.warning(
    "**Prototype de recherche, pas un dispositif médical.** Ne pas utiliser pour un diagnostic. "
    "Les modèles ont été entraînés sur un seul centre (LIMUC) : les performances peuvent "
    "baisser sur des images d'autres endoscopes.",
    icon="⚠️",
)

files = st.file_uploader(
    "Dépose une ou plusieurs images d'endoscopie",
    type=["bmp", "png", "jpg", "jpeg", "tif", "tiff"],
    accept_multiple_files=True,
)
if not files:
    st.info("Formats acceptés : BMP, PNG, JPG, TIFF. Les images ne quittent pas ton ordinateur.")
    st.stop()

rows = []
progress = st.progress(0.0, text="Analyse…")
results = []
for i, f in enumerate(files):
    data = f.getvalue()
    results.append((f.name, data, predict_bytes(data, names)))
    progress.progress((i + 1) / len(files), text=f"Analyse : {i + 1}/{len(files)} image(s)")
progress.empty()

# ----- Résumé (plusieurs images) -----
if len(results) > 1:
    worst = max(r["mayo"] for _, _, r in results)
    st.subheader(f"Résumé : score maximal sur {len(results)} images = Mayo {worst}")
    st.caption("En clinique, le score de Mayo endoscopique retient l'atteinte la plus sévère observée.")

for name, data, r in results:
    image = Image.open(BytesIO(data)).convert("RGB")
    st.divider()
    st.markdown(f"#### {name}")
    c1, c2, c3 = st.columns([1, 1, 0.9])
    c1.image(image, caption="Image d'origine", width="stretch")
    c2.image(overlay_red(image, r["cam"], r["expected"], max_alpha=opacity),
             caption="Carte de chaleur (Grad-CAM)", width="stretch")
    with c3:
        st.metric("Score de Mayo", f"Mayo {r['mayo']}")
        st.write(DESCRIPTIONS[r["mayo"]])
        st.metric("Estimation continue", f"{r['expected']:.2f} / 3")
        st.caption("Moyenne pondérée par les probabilités : utile entre deux grades "
                   "(ex. 1.4 = entre Mayo 1 et 2).")
        for k, p in enumerate(r["probs"]):
            st.progress(float(p), text=f"Mayo {k} : {100 * p:.1f} %")
        if r["mayo"] != r["mayo_argmax"]:
            st.caption(f"Classe la plus probable : Mayo {r['mayo_argmax']} ; décision finale par "
                       "seuils ordinaux réglés en validation.")
    rows.append({"image": name, "mayo": r["mayo"], "estimation": round(r["expected"], 3),
                 **{f"p_mayo{k}": round(float(p), 4) for k, p in enumerate(r["probs"])}})

st.divider()
df = pd.DataFrame(rows)
st.dataframe(df, width="stretch", hide_index=True)
st.download_button("Télécharger les résultats (CSV)", df.to_csv(index=False).encode("utf-8"),
                   file_name="mayo_predictions.csv", mime="text/csv")
