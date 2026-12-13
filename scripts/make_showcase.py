"""
Build the showcase figures used in the README and for sharing the project.

    python scripts/make_showcase.py

Needs the LIMUC test set in data/raw/LIMUC/test_set/ and the checkpoints in models/.
Writes:
    docs/images/gradcam_examples.png   one image per Mayo grade, original vs. activation map
    docs/images/social_card.png        1080x1350 portrait card for LinkedIn / slides
                                       (charts only: no endoscopy photo, which social
                                       networks flag as sensitive content)

The four images come from the official LIMUC test set (CC BY 4.0) and were
graded correctly by the ensemble.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gradcam import MayoPredictor, overlay_red  # noqa: E402

TEST_DIR = ROOT / "data" / "raw" / "LIMUC" / "test_set"
OUT_DIR = ROOT / "docs" / "images"
EXAMPLES = {0: "UC_patient_328_7", 1: "UC_patient_128_26",
            2: "UC_patient_468_8", 3: "UC_patient_150_2"}
GRADE_NAMES = ["Normal / inactive", "Mild", "Moderate", "Severe"]

INK, MUTED, ACCENT, BG = "#1B2430", "#5B6675", "#0F6E6A", "#FFFFFF"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})


def crop_frame(image):
    """Remove the black border of the endoscope video so the tissue fills the tile."""
    w, h = image.size
    return image.crop((int(0.03 * w), int(0.09 * h), int(0.97 * w), int(0.91 * h)))


def run():
    predictor = MayoPredictor()
    rows = []
    for grade, name in EXAMPLES.items():
        image = Image.open(TEST_DIR / f"Mayo {grade}" / f"{name}.bmp").convert("RGB")
        r = predictor.predict(image)
        rows.append((grade, crop_frame(image), crop_frame(overlay_red(image, r["cam"], r["expected"])), r))
        print(f"{name}: true Mayo {grade}, predicted Mayo {r['mayo']} (E = {r['expected']:.2f})")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    readme_figure(rows)
    social_card()


def readme_figure(rows):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), facecolor=BG)
    for col, (grade, original, overlay, r) in enumerate(rows):
        axes[0, col].imshow(original)
        axes[0, col].set_title(f"Mayo {grade} · {GRADE_NAMES[grade]}", fontsize=14,
                               fontweight="bold", loc="left", pad=8)
        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"Predicted Mayo {r['mayo']} · estimate {r['expected']:.2f} / 3",
                               fontsize=12, color=MUTED, loc="left", pad=6)
    for a in axes.flat:
        a.axis("off")
    axes[0, 0].text(-0.06, 0.5, "Image", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=13, color=MUTED)
    axes[1, 0].text(-0.06, 0.5, "Activation map", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=13, color=MUTED)
    fig.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "gradcam_examples.png", dpi=110, facecolor=BG)
    plt.close(fig)


def social_card():
    """Text-and-chart card without endoscopy photos (social networks flag them as sensitive)."""
    import numpy as np
    import pandas as pd
    from matplotlib.colors import LinearSegmentedColormap

    preds = pd.read_csv(ROOT / "results" / "test_predictions_ensemble.csv")
    cm = np.zeros((4, 4), dtype=int)
    for t, p in zip(preds["true"], preds["pred_thresholds"]):
        cm[t, p] += 1
    share = cm / cm.sum(axis=1, keepdims=True)
    teal = LinearSegmentedColormap.from_list("teal", ["#F1F7F6", "#A8D5CF", "#3AA89F", "#0F6E6A", "#08413F"])

    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=BG)
    fig.text(0.07, 0.955, "UC-VISION", fontsize=15, color=ACCENT, fontweight="bold", va="top")
    fig.text(0.07, 0.925, "Grading ulcerative colitis\nfrom endoscopy images",
             fontsize=34, fontweight="bold", va="top", linespacing=1.1)
    fig.text(0.07, 0.815, "Deep learning predicts the Mayo endoscopic score (0–3), the\n"
             "scale used to rate how active the disease is.",
             fontsize=15, color=MUTED, va="top", linespacing=1.35)

    # Confusion matrix, as a share of each true grade
    ax = fig.add_axes([0.20, 0.375, 0.62, 0.34])
    ax.imshow(share, cmap=teal, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            v = share[i, j]
            ax.text(j, i - 0.08, f"{v:.0%}", ha="center", va="center", fontsize=19,
                    fontweight="bold", color="white" if v > 0.5 else INK)
            ax.text(j, i + 0.24, f"{cm[i, j]:,}", ha="center", va="center", fontsize=10.5,
                    color="#E6F2F0" if v > 0.5 else MUTED)
    ax.set_xticks(range(4), [f"Mayo {k}" for k in range(4)], fontsize=12.5, color=INK)
    ax.set_yticks(range(4), [f"Mayo {k}" for k in range(4)], fontsize=12.5, color=INK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, 4), minor=True)
    ax.grid(which="minor", color=BG, linewidth=3)
    ax.tick_params(which="minor", length=0)
    fig.text(0.51, 0.752, "Predicted grade", ha="center", fontsize=13, color=MUTED)
    fig.text(0.185, 0.545, "True grade", rotation=90, va="center", fontsize=13, color=MUTED)
    fig.text(0.07, 0.345, "Test set: 1,686 images from 86 patients never seen in training. Errors stay\n"
             "between neighbouring grades: no Mayo 0 image was ever called Mayo 3.",
             fontsize=13, color=MUTED, va="top", linespacing=1.4)

    # Key figures
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.265, 0.265], color="#D9DEE4", lw=1))
    stats = [("0.880", "quadratic\nweighted kappa"), ("0.761", "macro-F1\n(from 0.67 at baseline)"),
             ("6", "models in the\nensemble")]
    for i, (value, label) in enumerate(stats):
        x = 0.07 + i * 0.30
        fig.text(x, 0.235, value, fontsize=34, fontweight="bold", color=ACCENT, va="top")
        fig.text(x, 0.18, label, fontsize=13, color=MUTED, va="top", linespacing=1.3)
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.095, 0.095], color="#D9DEE4", lw=1))
    fig.text(0.07, 0.07, "Ordinal loss · DenseNet121 + ConvNeXt-Tiny · Grad-CAM maps · web app",
             fontsize=12, color=INK, va="top")
    fig.text(0.07, 0.035, "Public LIMUC dataset (CC BY 4.0) · Research prototype, not a medical device",
             fontsize=11, color=MUTED, va="top")
    fig.savefig(OUT_DIR / "social_card.png", dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    run()
