# Project log

Everything done, learned and decided in the project: results, technical choices, pitfalls and next steps. Usage details are in [README.md](README.md) (commands, web interface) and [GUIDE_GPU.md](GUIDE_GPU.md) (Kaggle and Colab).

## 1. Problem

- **Task:** predict the **Mayo endoscopic subscore (0–3)** from colonoscopy images of ulcerative colitis.
- **Data:** LIMUC. `train_and_validation_sets.zip` (1.6 GB) provides **7,549 training and 2,025 validation images**, split **by patient** (no shared patient). The official test set has **1,686 images** from **86 unseen patients**. Images are 352×288.
- **Imbalanced classes.** Test set: Mayo 0 = 925, Mayo 1 = 464, Mayo 2 = 177, Mayo 3 = 120.
- **Main metric: macro-F1.** Also tracked: QWK (quadratic weighted kappa, the standard for ordinal scores), balanced accuracy and accuracy.
- **Realistic ceiling: about 0.76–0.78 test macro-F1.** Beyond that, errors overlap with disagreement between expert annotators, mainly between Mayo 0 and 1.

## 2. Results history

| Stage | Model | Val F1 | Test F1 | Test QWK |
|---|---|---|---|---|
| Exp. 1–5 (archived) | DenseNet121, last block unfrozen, cross-entropy, 224×224 | ≈ 0.67 (plateau) | — | — |
| Exp. 6 | **Ordinal DenseNet121**, seed 42, CPU, epoch 10 | 0.7211 | 0.727 (argmax) / **0.746** (thresholds) | 0.870 |
| | Ordinal DenseNet121, seed 1 / seed 2 | — / 0.7220 | — / 0.742 (argmax) | — / 0.868 |
| | Ensemble of the 3 DenseNet121 (thresholds) | — | 0.748 | 0.877 |
| Kaggle GPU | ConvNeXt-Tiny, DenseNet settings (before the EMA fix) | 0.7336 (ep. 2) | — | — |
| | ConvNeXt-Tiny, EMA fixed, DenseNet settings | 0.7336 (ep. 2) | 0.708 / 0.718 | 0.857 |
| | **Regularised ConvNeXt-Tiny** (`convnext_reg`) | 0.7302 (ep. 4) | **0.732** / 0.727 | 0.869 |
| | **convnext_reg + DenseNet seed 2** | — | **0.7645** (argmax) / 0.751 (thresholds) | **0.879** |
| | Regularised ConvNeXt seed 42 (retrained, identical) / seed 1 / seed 2 | 0.7302 / 0.7238 / 0.7222 | 0.732 / 0.745 / 0.729 (argmax) | 0.869 / 0.869 / 0.862 |
| | Ensemble of 3 regularised ConvNeXt | — | 0.741 (argmax) / 0.744 (thresholds) | 0.873 |
| | 3 ConvNeXt + DenseNet seed 2 | — | 0.749 (argmax) / 0.753 (thresholds) | 0.877 |
| CPU | **3 DenseNet + 3 ConvNeXt** (all models) | — | 0.753 (argmax) / **0.761** (thresholds) | **0.880** |

**Current reference result: macro-F1 0.761, balanced accuracy 0.774, QWK 0.880 on the test set**, with the 6-model ensemble (3 DenseNet121 + 3 regularised ConvNeXt-Tiny) and validation-tuned thresholds (`results/eval_ensemble6_cpu.log`). Nothing in it was chosen by looking at the test set, so this is the number to report. The 0.7645 (convnext_reg + DenseNet seed 2, argmax) is higher, but that pair and rule were chosen after seeing test results: it is optimistic.

## 3. Why the early experiments plateaued at 0.67

- Cross-entropy ignores the ordering 0 < 1 < 2 < 3.
- Only the last block was trained, with frozen BatchNorm and a learning rate that was too low.
- Images were squashed to 224×224, i.e. distorted.
- Little or no augmentation.

## 4. Current recipe (`src/train_ordinal.py`)

**Architecture:** an ImageNet-pretrained backbone, a linear 4-way head, then a softmax.
- `densenet121`: 8 M parameters, head `Dropout(0.3) → Linear(1024 → 4)`.
- `convnext_tiny`: 28 M parameters, stages of [3, 3, 9, 3] blocks, head `LayerNorm → Linear(768 → 4)`.
- `efficientnet_v2_s`: available, not tested yet.

**Ordinal loss:** weighted cross-entropy (weights = square root of inverse frequencies, label smoothing 0.05) + **CDW-CE** (class distance weighted cross-entropy, alpha = 2). A 0 → 3 error costs much more than a 0 → 1 error.

**Training:**
- The whole network is fine-tuned, BatchNorm included.
- AdamW with two learning rates: backbone 1e-4, head 1e-3.
- One warm-up epoch, then cosine decay, updated every batch.
- Gradient clipping at 5, early stopping with `PATIENCE = 6`.
- Automatic mixed precision (float16) on GPU.

**Images:** 240×288 by default for DenseNet on CPU, 288×352 (full resolution) on GPU. The aspect ratio is always preserved.

**Augmentation:** random resized crop, horizontal and vertical flips, 20° rotation, colour jitter.

**Weight EMA:** an exponential moving average of the weights, evaluated from epoch 3. Its decay has a warm-up, `decay = min(0.999, (1+n)/(10+n))`.

**Decision:**
- TTA over 3 views (original, horizontal flip, vertical flip).
- Two possible rules:
  - (a) **argmax**;
  - (b) **ordinal thresholds** on `E[y] = Σ k·p_k`, tuned on validation and stored in the `.pth`.
- The **best checkpoint is selected** on validation argmax F1 (threshold F1 is optimistic on validation).

**Ensemble:** mean of the probabilities and of the thresholds of several `.pth` files. Each checkpoint stores its backbone and image size, so architectures can be mixed.

**Command-line options:** `--smoke`, `--seed`, `--epochs`, `--backbone`, `--image-size H W`, `--batch-size`, `--name`, `--backbone-lr`, `--weight-decay`, `--drop-path`.

**ConvNeXt setting that works:**
```
--backbone convnext_tiny --image-size 288 352 --batch-size 32 --epochs 15
--backbone-lr 5e-5 --weight-decay 0.05 --drop-path 0.2
```

## 5. Lessons learned

1. **A GPU does not make the model better by itself;** it allows many more experiments. One epoch takes about 32 min on a laptop CPU versus about 2.4 min on a Kaggle T4.
2. **EMA bug with a fixed 0.999 decay.** With batch size 32 there are only 235 steps per epoch. At epoch 3 the EMA still held about 50% of the initial weights and F1 dropped from 0.73 to 0.45. A warm-up on the decay fixed it.
3. **ConvNeXt overfits with the DenseNet settings.** The peak came at epoch 2 and the test score was disappointing (0.708 vs 0.734 on validation). With LR 5e-5, weight decay 0.05 and drop path 0.2, the peak moves to epoch 4 and the test score reaches 0.732, matching validation.
4. **Mixing architectures pays more than adding seeds.** DenseNet + ConvNeXt gives +2.3 points over the best single model (pair chosen on test, so optimistic), mostly on Mayo 2 (F1 from 0.64 to 0.71). In contrast, 3 ConvNeXt seeds add only about 1 point over a single one (0.744 vs 0.732, thresholds), and adding a DenseNet then brings another point (0.753).
5. **Remaining errors are almost all between adjacent grades** (0↔1 and 2↔3). The model almost never confuses 0 and 3.
6. **Methodology.**
   - Thresholds are tuned on validation, never on test.
   - Do not choose the decision rule (argmax or thresholds) or the ensemble composition **by looking at the test set**, otherwise the reported score is optimistic. Fix one rule for the report and choose the ensemble on validation.
7. **Dropout vs drop path.**
   - Dropout disables units in the head. It is used on DenseNet and absent from the ConvNeXt head.
   - Drop path skips entire residual blocks. It is the right regulariser for ConvNeXt.
   - Plain dropout inside convolutional layers is not recommended.

## 6. Kaggle workflow and known pitfalls

**Private Kaggle dataset `test-set-ucvision`** containing:
- `code_et_csv.zip`: code and CSVs, to rebuild after every code change;
- `train_and_validation_sets.zip`;
- `test_set.zip`;
- `ordinal_seed2_best_model.pth`.

**Notebook cells** (`notebooks/kaggle_train.ipynb`):
1. Setup: finds the files in `/kaggle/input`, extracts them and creates symlinks under `/kaggle/working/UC_Vision_AI`.
2. `--smoke`: quick check, writes `smoke_best_model.pth` so nothing is overwritten.
3. Training + `evaluate_ordinal.py`.
4. Moves the new `.pth` and `.csv` files to the root of `/kaggle/working` and deletes the rest.

**Running:** **Save Version → Save & Run All (Commit)**. Only a commit stores the *Output*; an interactive session leaves nothing there (its files can be downloaded from the side panel).

**Known pitfalls:**

| Symptom | Cause | Fix |
|---|---|---|
| `forbidden character in name ('\')` | `Compress-Archive` writes `\` | zip with Python (`p.as_posix()`) |
| ZIP not found | Kaggle extracts ZIP files | the code also accepts the extracted folder |
| `NameResolutionError` with pip | Internet disabled | Settings → Internet ON (phone-verified account) |
| `FileExistsError` on symlink | setup cell rerun | `link()` replaces the existing link |
| `Weights only load failed` | PyTorch ≥ 2.6 and numpy scalars in the `.pth` | `weights_only=False` + metrics stored as floats |
| Smoke test overwrote `ordinal_best_model.pth` | no dedicated name | `--smoke` now writes `smoke_best_model.pth` |
| Empty Output | session not committed | commit, or download from the side panel |
| Output twice as large as needed (~750 MB) | the copy cell uses `cp`, so models exist twice | fixed: the last cell now uses `mv` (download files one by one for older runs) |
| Downloaded `.pth` named `.zip` | browser renames the file (a `.pth` is a ZIP archive) | rename back to `.pth`; the size matches exactly |

**Harmless warning:** `lr_scheduler.step() before optimizer.step()` comes from the AMP GradScaler skipping the first step.

## 7. Next steps (by priority)

1. Done (2026-12-10): the three ConvNeXt checkpoints are in `models/`, their histories in `results/`, and the 6-model ensemble is evaluated (0.761 with thresholds).
2. Done (2026-12-10, redesigned 2026-12-11): **web interface** `app/app.py` (Streamlit) + `src/gradcam.py`.
   - Image upload, Mayo score (6-model ensemble, thresholds), continuous estimate E[y], probabilities, CSV export, examination summary.
   - Red Grad-CAM map: gradient of E[y] on the output of `model.features`, averaged over the 6 models.
   - Opacity × min(1, E/1.5) so that a normal image stays almost uncoloured; the black endoscope masks are excluded.
   - About 10 s per image on CPU. Tested in the browser on Mayo 0–3 test images, in light and dark themes.
   - Pitfall: DenseNet applies an in-place ReLU after `features`; the hook returns `output.clone()` so the stored activations stay intact.
   - Theme in `app/.streamlit/config.toml` (IBM Plex Sans, neutral surfaces, teal accent, light and dark).
   - Ideas: deployment on Hugging Face Spaces (weights hosted outside GitHub), Grad-CAM++ or per-class maps.
2b. Prepared (2026-12-11): **invite-only online deployment** (see DEPLOYMENT.md).
   - Hosting: private Streamlit Community Cloud app (viewers invited by e-mail, sign-in handled by Streamlit, HTTPS), code from the private GitHub repository, weights from a private Hugging Face model repository with a read-only token (`HF_MODEL_REPO`, `HF_TOKEN` secrets).
   - App: research-use acknowledgement at the start of every session, per-session result cache (nothing shared between users or kept), 25 MB per file, 60 images per analysis, unreadable files skipped.
   - `create_model(..., pretrained=False)` for inference: no ImageNet download when a checkpoint is loaded.
   - `app/requirements.txt` uses CPU-only PyTorch wheels; `scripts/upload_weights.py` refuses public repositories.
   - Not yet deployed: needs the author's Hugging Face and Streamlit accounts.
2c. Done (2026-12-13): **repository prepared for public release**.
   - Local Windows paths removed from the logs; MIT `LICENSE` for the code; LIMUC dataset citation and a licence section in the README.
   - `scripts/make_showcase.py` builds `docs/images/gradcam_examples.png` (README) from four correctly graded test images, and `docs/images/social_card.png` (1080×1350, for LinkedIn): confusion matrix and key figures only, because LinkedIn flags endoscopy photos as sensitive content.
   - History checked: no secrets or large files. The commit author e-mail becomes visible once the repository is public.
3. Done (2026-12-11): **lighter Kaggle Output**. The last notebook cell now uses `mv` and deletes `UC_Vision_AI/`, so each file appears once.
4. **Add `--split val` to `evaluate_ordinal.py`** to choose the ensemble on validation, then run a single final test evaluation.
5. **Try a regularised EfficientNetV2-S,** a third architecture for diversity.
6. **Train on train + validation** for a fixed number of epochs (≈ 5): 25% more data.
7. Optional: dropout in the ConvNeXt head, Mixup / CutMix, tuning `CDW_ALPHA` and `CDW_WEIGHT`.

## 8. File organisation

- `src/`: current code (`train_ordinal.py`, `evaluate_ordinal.py`, `gradcam.py`, `dataset.py`, `preparation/`).
- `app/app.py`: the Streamlit web interface (`.venv\Scripts\streamlit.exe run app/app.py`).
- `models/`: `.pth` checkpoints, not versioned (too large).
- `results/`: histories, logs, metrics and test predictions.
- `legacy_experiments/`: experiments 1 to 5 (code comments in French, not maintained).
- `kaggle_upload/`: the ZIP uploaded to Kaggle.
- `data/raw/`: LIMUC, not versioned. `data/processed/`: metadata CSVs.
- `notebooks/kaggle_train.ipynb`: the full Kaggle notebook (setup, smoke test, training, evaluation, output preparation).

## 9. Git repository

- GitHub repository `Kaanakbas-eth-cse/UC_VISION_AI`, branch `main` (private, ready to be made public since 2026-12-13).
- **Excluded** by `.gitignore`: `.venv/`, `data/raw/`, `*.pth`, `kaggle_upload/`, `results/smoke_*`.
- `requirements.txt` pins exact versions (Python 3.11.9, torch 2.15.0, torchvision 0.29.2, streamlit 1.67.0).
- LIMUC: Zenodo, doi:10.5281/zenodo.5827695, CC BY 4.0. Source and citations are in the README.
- Commits written with Claude carry a `Co-Authored-By: Claude` trailer, and the README acknowledges it: a transparency choice by the author.
- The documentation was translated to English on 2026-12-11 (earlier commit messages are in French).
- **Risk:** the working copy lives in a OneDrive-synced folder, which can corrupt `.git`. Moving it to a non-synced folder (e.g. `C:\Projets\UC_Vision_AI`) and recreating `.venv` is recommended.
