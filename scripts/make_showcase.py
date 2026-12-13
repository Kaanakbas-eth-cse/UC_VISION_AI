"""
Build the showcase figures used in the README and for sharing the project.

    python scripts/make_showcase.py

Needs the LIMUC test set in data/raw/LIMUC/test_set/ and the checkpoints in models/.
Writes:
    docs/images/gradcam_examples.png   one image per Mayo grade, original vs. activation map
    docs/images/social_card.png        1080x1350 portrait card (LinkedIn / slides)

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
    social_card(rows)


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


def social_card(rows):
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=BG)
    fig.text(0.06, 0.955, "UC-VISION", fontsize=15, color=ACCENT, fontweight="bold", va="top")
    fig.text(0.06, 0.925, "Grading ulcerative colitis\nfrom endoscopy images",
             fontsize=34, fontweight="bold", va="top", linespacing=1.1)
    fig.text(0.06, 0.815, "Mayo endoscopic score (0–3) with deep learning, and a map of the "
             "regions that drive each prediction.", fontsize=14.5, color=MUTED, va="top", wrap=True)

    # 2 x 2 grid of activation maps
    left, top, w, h, gx, gy = 0.06, 0.775, 0.43, 0.27, 0.02, 0.045
    for i, (grade, _, overlay, r) in enumerate(rows):
        x = left + (i % 2) * (w + gx)
        y = top - (i // 2 + 1) * h - (i // 2) * gy
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(overlay)
        ax.axis("off")
        fig.text(x, y - 0.008, f"Mayo {grade} · {GRADE_NAMES[grade]}", fontsize=14,
                 fontweight="bold", va="top")

    # Key figures
    stats = [("0.880", "quadratic weighted kappa"), ("0.761", "macro-F1"), ("1,686", "test images")]
    for i, (value, label) in enumerate(stats):
        x = 0.06 + i * 0.30
        fig.text(x, 0.115, value, fontsize=30, fontweight="bold", color=ACCENT, va="top")
        fig.text(x, 0.065, label, fontsize=12.5, color=MUTED, va="top")
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.135, 0.135], color="#D9DEE4", lw=1))
    fig.text(0.06, 0.025, "Public LIMUC dataset · ConvNeXt-Tiny + DenseNet121 ensemble · "
             "Research prototype, not a medical device", fontsize=10.5, color=MUTED)
    fig.savefig(OUT_DIR / "social_card.png", dpi=100, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    run()
