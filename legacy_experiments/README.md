# Legacy experiments (archived)

Experiments 1 to 5. They were **superseded by the ordinal model** (`src/train_ordinal.py`) and are kept for reference and comparison. Their code comments are in French and the scripts are not maintained.

All scores below are measured on the **validation** set, not on the test set.

| # | Script (`code/`) | Idea | Best macro-F1 (validation) |
|---|---|---|---|
| 1 | `train.py` (+ `model.py`, `data_loaders.py`) | Frozen DenseNet121 baseline, only the classifier is trained | 0.642 |
| 2 | `train_finetune.py` (+ `model_finetune.py`) | Last block (`denseblock4`) unfrozen | 0.665 |
| 3 | `train_aug.py` (+ `data_loaders_aug.py`) | Exp. 2 + light augmentation | 0.657 |
| 4 | `train_efficientnet.py` (+ `model_efficientnet.py`) | EfficientNet-B0 | 0.650 |
| 5 | `train_clean.py` (+ `data_loaders_clean.py`) | Exp. 2 on the cleaned metadata (`*_clean.csv`) | 0.668 |

**Why they plateaued around 0.67:**
- cross-entropy ignores the ordering of Mayo grades;
- only the last block was trained, with frozen BatchNorm and a very low learning rate;
- images were squashed to 224×224;
- little or no augmentation.

**Contents:**
- `code/`: the scripts. `dataset.py` is a copy of the one in `src/` so that the scripts run on their own. To rerun one: `cd legacy_experiments/code`, then `python train_clean.py`.
- `models/`: the `.pth` weights of these experiments (not versioned).
- `results/`: training histories and `experiment_comparison.csv`.
