"""
Final evaluation on the official LIMUC test set (1,686 images, 86 patients
absent from train/validation), for models trained with train_ordinal.py.

* 1 model  : simple evaluation.
* several  : ENSEMBLE -> mean of the models' probabilities and mean of the
             thresholds each one tuned on validation. Thresholds are NEVER
             tuned on the test set (the score would be optimistic).

Two results are reported:
  - argmax     : most probable class
  - thresholds : ordinal decision with the saved thresholds (recommended)

Usage (from src/):
  python evaluate_ordinal.py
  python evaluate_ordinal.py ordinal_best_model.pth ordinal_seed1_best_model.pth ordinal_seed2_best_model.pth

Outputs in results/:
  test_metrics_<name>.csv      -> overall metrics
  test_predictions_<name>.csv  -> prediction and probabilities for each image
"""

from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import confusion_matrix, classification_report

# Reuse exactly the same model, transforms and metrics as during training.
from train_ordinal import (
    create_model, make_val_transforms, predict_probs, metrics, apply_thresholds,
    PROJECT_DIR, MODEL_DIR, RESULTS_DIR, NUM_CLASSES, IMAGE_SIZE,
)

# Test set: folders "Mayo 0" ... "Mayo 3" containing the .bmp images
TEST_DIR = PROJECT_DIR / "data" / "raw" / "LIMUC" / "test_set"


def main():
    names = sys.argv[1:] or ["ordinal_best_model.pth"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)

    # ----- 1. Test set -----
    # ImageFolder derives the label from the folder name, sorted alphabetically:
    # "Mayo 0" -> 0, ..., "Mayo 3" -> 3 (checked by the assert).
    test_ds = datasets.ImageFolder(TEST_DIR)
    assert test_ds.classes == [f"Mayo {i}" for i in range(NUM_CLASSES)], test_ds.classes
    print("Test images:", len(test_ds))

    # ----- 2. Predictions of each model -----
    all_probs, all_thresholds = [], []
    for name in names:
        # weights_only=False: our checkpoints also contain metrics, which
        # PyTorch >= 2.6 refuses by default. Safe here because these are OUR
        # own files (never do this with a .pth from an unknown source).
        ckpt = torch.load(MODEL_DIR / name, map_location=device, weights_only=False)
        # Each model is evaluated with ITS backbone and ITS image size
        # (stored in the .pth by train_ordinal.py).
        model = create_model(ckpt.get("backbone", "densenet121"), pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_ds.transform = make_val_transforms(tuple(ckpt.get("image_size", IMAGE_SIZE)))
        loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
        probs, labels = predict_probs(model, loader, device)   # with TTA (flips)
        all_probs.append(probs)
        all_thresholds.append(ckpt["thresholds"])
        m = metrics(labels, probs.argmax(1))
        print(f"{name}: epoch {ckpt['epoch']}  val F1 {ckpt['macro_f1']:.4f}  "
              f"test F1 {m['macro_f1']:.4f}  test QWK {m['qwk']:.4f}")

    # ----- 3. Ensemble: mean of probabilities and thresholds -----
    probs = np.mean(all_probs, axis=0)
    thresholds = np.mean(all_thresholds, axis=0)
    preds = {"argmax": probs.argmax(1), "thresholds": apply_thresholds(probs, thresholds)}

    # ----- 4. Metrics, confusion matrix, per-class report -----
    rows = []
    for mode, p in preds.items():
        m = metrics(labels, p)
        rows.append({"mode": mode, "models": " + ".join(names), **m})
        print(f"\n===== TEST - {mode}" + (f" {np.round(thresholds, 3).tolist()}" if mode == "thresholds" else ""))
        print("  ".join(f"{k} {v:.4f}" for k, v in m.items()))
        print(confusion_matrix(labels, p, labels=list(range(NUM_CLASSES))))
        print(classification_report(labels, p, digits=3, zero_division=0))

    # ----- 5. Save the results -----
    tag = "ensemble" if len(names) > 1 else Path(names[0]).stem
    out = RESULTS_DIR / f"test_metrics_{tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame({
        "image": [Path(p).name for p, _ in test_ds.samples],
        "true": labels, **{f"pred_{k}": v for k, v in preds.items()},
        **{f"p{i}": probs[:, i] for i in range(NUM_CLASSES)},
    }).to_csv(RESULTS_DIR / f"test_predictions_{tag}.csv", index=False)
    print("Results:", out)


if __name__ == "__main__":
    main()
