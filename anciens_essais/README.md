# Anciens essais (archivés)

Ce dossier contient les expériences 1 à 5. Elles ont été **dépassées par le modèle ordinal** (`src/train_ordinal.py`) mais sont gardées pour le rapport et la comparaison.

Tous les scores ci-dessous sont mesurés sur la **validation**, pas sur le test.

| # | Script (`code/`) | Idée | Meilleur macro-F1 (validation) |
|---|---|---|---|
| 1 | `train.py` (+ `model.py`, `data_loaders.py`) | Baseline DenseNet121 gelé, seul le classifieur est entraîné | 0.642 |
| 2 | `train_finetune.py` (+ `model_finetune.py`) | Dégel du dernier bloc (`denseblock4`) | 0.665 |
| 3 | `train_aug.py` (+ `data_loaders_aug.py`) | Exp. 2 + augmentations légères | 0.657 |
| 4 | `train_efficientnet.py` (+ `model_efficientnet.py`) | EfficientNet-B0 | 0.650 |
| 5 | `train_clean.py` (+ `data_loaders_clean.py`) | Exp. 2 sur les métadonnées nettoyées (`*_clean.csv`) | 0.668 |

**Pourquoi ils plafonnaient autour de 0.67 :**
- la CrossEntropy ignore l'ordre des scores Mayo ;
- seul le dernier bloc était entraîné, avec la BatchNorm gelée et un learning rate très bas ;
- les images étaient écrasées en 224×224 ;
- il n'y avait pas (ou peu) d'augmentation.

**Contenu du dossier :**
- `code/` : les scripts. `dataset.py` est une copie de celui de `src/`, pour que les scripts tournent seuls. Pour en relancer un : `cd anciens_essais/code`, puis `python train_clean.py`.
- `models/` : les poids `.pth` de ces expériences, avec les checkpoints.
- `results/` : les historiques d'entraînement et `experiment_comparison.csv`.
