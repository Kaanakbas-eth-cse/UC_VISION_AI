"""
=====================================================================
UC-VISION AI - EVALUATION FINALE SUR LE TEST SET
=====================================================================

Évalue un ou plusieurs modèles entraînés avec train_ordinal.py sur le
test set officiel LIMUC (1686 images, 86 patients absents de train/val).

* 1 modèle  : évaluation simple.
* plusieurs : ENSEMBLE -> on fait la moyenne des probabilités des modèles,
              et la moyenne des seuils que chacun a réglés en validation.
              Les seuils ne sont JAMAIS réglés sur le test (sinon le score
              serait trop optimiste).

Deux résultats sont affichés :
  - argmax     : classe la plus probable
  - thresholds : décision ordinale avec les seuils sauvegardés (recommandé)

Utilisation (depuis src/) :
  python evaluate_ordinal.py
  python evaluate_ordinal.py ordinal_best_model.pth ordinal_seed1_best_model.pth ordinal_seed2_best_model.pth

Sorties dans results/ :
  test_metrics_<nom>.csv      -> métriques globales
  test_predictions_<nom>.csv  -> prédiction et probabilités pour chaque image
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

# On réutilise exactement le même modèle, les mêmes transformations et les
# mêmes métriques que pendant l'entraînement.
from train_ordinal import (
    create_model, make_val_transforms, predict_probs, metrics, apply_thresholds,
    PROJECT_DIR, MODEL_DIR, RESULTS_DIR, NUM_CLASSES, IMAGE_SIZE,
)

# Test set : dossiers "Mayo 0" ... "Mayo 3" contenant les images .bmp
TEST_DIR = PROJECT_DIR / "data" / "raw" / "LIMUC" / "test_set"


def main():
    names = sys.argv[1:] or ["ordinal_best_model.pth"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)

    # ----- 1. Chargement du test set -----
    # ImageFolder donne le label à partir du nom du dossier, trié par ordre
    # alphabétique : "Mayo 0" -> 0, ..., "Mayo 3" -> 3 (vérifié par l'assert).
    test_ds = datasets.ImageFolder(TEST_DIR)
    assert test_ds.classes == [f"Mayo {i}" for i in range(NUM_CLASSES)], test_ds.classes
    print("Images Test :", len(test_ds))

    # ----- 2. Prédictions de chaque modèle -----
    all_probs, all_thresholds = [], []
    for name in names:
        # weights_only=False : nos checkpoints contiennent aussi des métriques
        # (nombres numpy) que PyTorch >= 2.6 refuse par défaut. Sans danger
        # ici car ce sont NOS propres fichiers (ne jamais le faire avec un
        # .pth téléchargé d'une source inconnue).
        ckpt = torch.load(MODEL_DIR / name, map_location=device, weights_only=False)
        # Chaque modèle est évalué avec SON backbone et SA taille d'image
        # (enregistrés dans le fichier .pth par train_ordinal.py).
        model = create_model(ckpt.get("backbone", "densenet121")).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        test_ds.transform = make_val_transforms(tuple(ckpt.get("image_size", IMAGE_SIZE)))
        loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
        probs, labels = predict_probs(model, loader, device)   # avec TTA (flips)
        all_probs.append(probs)
        all_thresholds.append(ckpt["thresholds"])
        m = metrics(labels, probs.argmax(1))
        print(f"{name}: epoch {ckpt['epoch']}  val F1 {ckpt['macro_f1']:.4f}  "
              f"test F1 {m['macro_f1']:.4f}  test QWK {m['qwk']:.4f}")

    # ----- 3. Ensemble : moyenne des probabilités et des seuils -----
    probs = np.mean(all_probs, axis=0)
    thresholds = np.mean(all_thresholds, axis=0)
    preds = {"argmax": probs.argmax(1), "thresholds": apply_thresholds(probs, thresholds)}

    # ----- 4. Métriques, matrice de confusion, rapport par classe -----
    rows = []
    for mode, p in preds.items():
        m = metrics(labels, p)
        rows.append({"mode": mode, "models": " + ".join(names), **m})
        print(f"\n===== TEST - {mode}" + (f" {np.round(thresholds, 3).tolist()}" if mode == "thresholds" else ""))
        print("  ".join(f"{k} {v:.4f}" for k, v in m.items()))
        print(confusion_matrix(labels, p, labels=list(range(NUM_CLASSES))))
        print(classification_report(labels, p, digits=3, zero_division=0))

    # ----- 5. Sauvegarde des résultats -----
    tag = "ensemble" if len(names) > 1 else Path(names[0]).stem
    out = RESULTS_DIR / f"test_metrics_{tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame({
        "image": [Path(p).name for p, _ in test_ds.samples],
        "true": labels, **{f"pred_{k}": v for k, v in preds.items()},
        **{f"p{i}": probs[:, i] for i in range(NUM_CLASSES)},
    }).to_csv(RESULTS_DIR / f"test_predictions_{tag}.csv", index=False)
    print("Résultats :", out)


if __name__ == "__main__":
    main()
