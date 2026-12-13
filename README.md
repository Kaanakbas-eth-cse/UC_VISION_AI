# UC-Vision: Mayo endoscopic score estimation (LIMUC)

![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Automatic grading of the **Mayo endoscopic subscore (0–3)** from colonoscopy images of patients with ulcerative colitis, trained on the public LIMUC dataset. The repository contains the training and evaluation code, the experiment history, and a web interface that returns the score together with an activation map.

![One test image per Mayo grade (top) and the activation map of the ensemble (bottom)](docs/images/gradcam_examples.png)

*Images from the official LIMUC test set, one per grade, all graded correctly by the ensemble. Red marks the regions that pushed the predicted severity up (Grad-CAM). Figure built with `scripts/make_showcase.py`.*

**Key result:** quadratic weighted kappa **0.880** and macro-F1 **0.761** on 1,686 test images from 86 unseen patients, with an ensemble of three DenseNet121 and three ConvNeXt-Tiny models trained with an ordinal loss.

## Results

Official LIMUC test set: 1,686 images from 86 patients not seen during training or validation.

| Model | Macro-F1 | Balanced acc. | Accuracy | QWK |
|---|---|---|---|---|
| Early baseline (DenseNet121, last block unfrozen) | ~0.67 *(validation)* | ~0.67 | ~0.74 | ~0.80 |
| Ordinal DenseNet121, single model, thresholds | 0.746 | 0.751 | 0.793 | 0.870 |
| Ensemble of 3 ordinal DenseNet121, thresholds | 0.748 | 0.759 | 0.797 | 0.877 |
| Regularised ConvNeXt-Tiny, argmax | 0.732 | 0.732 | 0.795 | 0.869 |
| Ensemble of 3 regularised ConvNeXt-Tiny (seeds 42/1/2), thresholds | 0.744 | 0.760 | 0.790 | 0.873 |
| 3 ConvNeXt-Tiny + DenseNet121 (seed 2), thresholds | 0.753 | 0.768 | 0.799 | 0.877 |
| ConvNeXt-Tiny + DenseNet121 (seed 2), argmax *(selected on test, optimistic)* | 0.7645 | 0.758 | 0.813 | 0.879 |
| **3 DenseNet121 + 3 ConvNeXt-Tiny, thresholds** | **0.761** | **0.774** | **0.805** | **0.880** |

The reference result is the last row: it uses **every** trained model and a decision rule fixed in advance, with thresholds tuned on the validation set. Nothing in it was chosen by looking at the test set. The 0.7645 row is higher, but that model pair and the argmax rule were picked after seeing test results, so that score is optimistic.

The full history of experiments, lessons learned and next steps is in [PROJECT_LOG.md](PROJECT_LOG.md).

## Installation

Python 3.11.

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

## Data

The **LIMUC** dataset (*Labeled Images for Ulcerative Colitis*: 11,276 images, 564 patients, CC BY 4.0 licence) is **not included** in this repository. Download it from Zenodo: <https://doi.org/10.5281/zenodo.5827695>.

Place the files as follows. The training code reads the training ZIP directly, without extracting it.

```
data/raw/LIMUC/
├── train_and_validation_sets.zip     (1.6 GB, as downloaded)
└── test_set/                         (extracted test_set.zip: folders "Mayo 0" ... "Mayo 3")
```

The CSV files in `data/processed/` (image paths, patient IDs, Mayo scores and the patient-level train/validation split) are already in the repository, so `src/preparation/` does not need to be run again.

**Please cite:**
- Polat G., Kani H. T., Ergenc I., Ozen Alahdab Y., Temizel A., Atug O., *Labeled Images for Ulcerative Colitis (LIMUC) Dataset*, Zenodo, 2022. doi:10.5281/zenodo.5827695
- Polat G. et al., *Improving the Computer-Aided Estimation of Ulcerative Colitis Severity According to Mayo Endoscopic Score by Using Regression-Based Deep Learning*, Inflammatory Bowel Diseases 29(9), 2023. doi:10.1093/ibd/izac226
- Polat G. et al., *Class Distance Weighted Cross-Entropy Loss for Ulcerative Colitis Severity Estimation*, MIUA 2022. doi:10.1007/978-3-031-12053-4_12 (the CDW-CE loss used here)

## Repository layout

```
UC_Vision_AI/
├── README.md
├── GUIDE_GPU.md            training on a GPU (Kaggle / Colab) and what to try next
├── PROJECT_LOG.md          experiment history, results, lessons, next steps
├── DEPLOYMENT.md           hosting the web interface online, invite-only
├── requirements.txt        pinned library versions
├── app/
│   ├── app.py              web interface: image upload -> Mayo score + activation map
│   ├── requirements.txt    dependencies of the hosted app (CPU-only PyTorch)
│   └── .streamlit/         interface theme and upload limits
├── scripts/
│   ├── upload_weights.py   uploads the checkpoints to a private Hugging Face repository
│   └── make_showcase.py    builds the figures in docs/images/
├── docs/images/            README figure and a portrait card for presentations
├── notebooks/
│   └── kaggle_train.ipynb  ready-to-import Kaggle notebook (GPU training)
│
├── src/
│   ├── dataset.py              reads images directly from the LIMUC ZIP
│   ├── train_ordinal.py        training (ordinal loss, EMA, thresholds, ...)
│   ├── evaluate_ordinal.py     final test-set evaluation (single model or ensemble)
│   ├── gradcam.py              single-image prediction + Grad-CAM activation map
│   └── preparation/            data preparation and audits (already run)
│       ├── prepare_metadata.py        1. lists the images in the ZIP -> limuc_metadata.csv
│       ├── split_patients.py          2. train/validation split BY PATIENT
│       ├── create_clean_metadata.py   3. removes problematic images -> *_clean.csv
│       ├── verify_clean_metadata.py   4. checks that no patient is shared by train and val
│       └── audit_*.py, check_official_duplicates.py   quality checks
│
├── models/                 checkpoints (.pth, not versioned: too large for GitHub)
│   ├── ordinal_best_model.pth          DenseNet121, seed 42
│   ├── ordinal_seed1_best_model.pth    DenseNet121, seed 1
│   ├── ordinal_seed2_best_model.pth    DenseNet121, seed 2
│   └── convnext_reg*_best_model.pth    regularised ConvNeXt-Tiny (trained on Kaggle)
│
├── results/
│   ├── *_history.csv                   training curves (one row per epoch)
│   ├── *.log                           full training and evaluation logs
│   ├── test_metrics_*.csv              final test-set scores
│   └── test_predictions_*.csv          per-image test predictions
│
├── legacy_experiments/     experiments 1 to 5 (code and results), see its README
├── data/
│   ├── raw/LIMUC/          LIMUC images (not versioned, see "Data")
│   └── processed/          metadata CSVs (image path, patient, Mayo score)
└── kaggle_upload/          code_et_csv.zip for Kaggle (generated, not versioned)
```

## Commands

Run from the `src/` folder.

```powershell
cd src
..\.venv\Scripts\python.exe train_ordinal.py --smoke                 # quick check (~1 min)
..\.venv\Scripts\python.exe train_ordinal.py                         # full training (~32 min/epoch on CPU)
..\.venv\Scripts\python.exe train_ordinal.py --seed 1 --epochs 12    # another ensemble member
..\.venv\Scripts\python.exe evaluate_ordinal.py                      # evaluate the main model
..\.venv\Scripts\python.exe evaluate_ordinal.py ordinal_best_model.pth ordinal_seed1_best_model.pth ordinal_seed2_best_model.pth
```

GPU training of the ConvNeXt models is described in [GUIDE_GPU.md](GUIDE_GPU.md).

## Web interface

```powershell
.venv\Scripts\streamlit.exe run app/app.py
```

The interface opens at http://localhost:8501 and runs entirely on the local machine; images are not uploaded anywhere.

- **Input:** one or more white-light colonoscopy images (BMP, PNG, JPEG, TIFF).
- **Per image:**
  - the **Mayo score**, decided with ordinal thresholds;
  - a **continuous estimate** on the 0–3 scale, `E[y] = Σ k·p_k`, useful between two grades;
  - the probability of each grade.
- **Activation map (Grad-CAM):** red marks the regions that increased the predicted score.
  - Gradients are taken with respect to `E[y]` and averaged over the ensemble.
  - Intensity also scales with the estimated severity, so normal mucosa stays almost uncoloured.
  - The black frame and masks of the endoscope video are excluded.
  - The map shows what influenced the model; it is not a lesion segmentation.
- **Several images:** highest score across the examination, results table and CSV export.
- **Two modes:** the 6-model ensemble (about 10 s per image on a CPU) or a single DenseNet121 (faster).

**Online, invite-only access:** the interface can be hosted as a private Streamlit Community Cloud app, with the weights in a private Hugging Face repository. Every session starts with a research-use acknowledgement. See [DEPLOYMENT.md](DEPLOYMENT.md).

From the command line: `cd src`, then `..\.venv\Scripts\python.exe gradcam.py image.bmp` writes `image_gradcam.png`.

**This is a research prototype, not a medical device.** The models were trained on single-centre data (LIMUC) and may perform worse on images from other endoscopes.

## What improved the model (from 0.67 to 0.76 macro-F1)

1. **Ordinal loss (CE + CDW-CE):** predicting 3 for a true 0 costs far more than predicting 1.
2. **Fine-tuning the whole network**, BatchNorm included.
3. **Undistorted images:** 288×240 (CPU) or 352×288 (GPU) instead of a 224×224 squash.
4. **Augmentation:** flips, rotations, random crops, colour jitter.
5. **EMA of the weights:** more stable validation.
6. **Ordinal decision thresholds** tuned on validation: about +2 macro-F1 points.
7. **Ensembles mixing architectures** (DenseNet121 + ConvNeXt-Tiny): the largest single gain after the loss.

**Remaining errors** are almost all between adjacent grades (0↔1 and 2↔3), which is also where expert annotators most often disagree.

## Licence

- **Code:** MIT, see [LICENSE](LICENSE).
- **LIMUC images** (in `docs/images/` and `results/audit_train_samples.png`) and the metadata derived from them: CC BY 4.0, from the LIMUC dataset cited above.
- **Trained weights** are not distributed in this repository.

## Acknowledgements

This project was developed with the assistance of **Claude** (Anthropic), used to write and review part of the code (training, evaluation, Kaggle notebook, web interface) and the documentation. Experiment design, training runs and the analysis of results were carried out by the author.
