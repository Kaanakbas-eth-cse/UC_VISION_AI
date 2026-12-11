# Training on a GPU

On a laptop CPU one epoch takes about **32 minutes**; on a GPU, even a free one, it takes **a few minutes**. A GPU does not make the model better by itself: it makes it possible to **test many more ideas**, which is where the gains come from.

The ready-to-use Kaggle notebook is [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb).

## 1. Which GPU

| Option | Cost | GPU | Notes |
|---|---|---|---|
| **Kaggle Notebooks** | free | 2× T4 or P100 | About 30 GPU hours per week. Sessions up to 12 h that can keep running in the background. **Recommended.** |
| **Google Colab** (free) | free | T4 | Very simple, but sessions can be interrupted (inactivity, time limits) and a GPU is not always available. |
| **Colab Pro** | ~€10/month | T4 / L4 / A100 | More stable and faster. |
| **University cluster** | often free for students | varies | Ask your lab or IT service. |
| RunPod, Vast.ai, Lambda | ~€0.3–1/hour | any | Billed by the hour; requires a Linux terminal. |

The code runs unchanged on a GPU: `train_ordinal.py` detects CUDA and enables mixed precision (about 2× faster).

## 2. What to upload

Only these files are needed (about 2.1 GB). Do **not** upload `.venv/` (Windows-only) or `legacy_experiments/`.

```
UC_Vision_AI/
├── src/                                           (whole folder)
├── data/processed/                                (the CSV files)
├── data/raw/LIMUC/train_and_validation_sets.zip   (1.6 GB)
├── data/raw/LIMUC/test_set.zip                    (see below)
└── models/*.pth                                   (only to compare or build an ensemble)
```

To zip the test set, **do not use `Compress-Archive`**: it writes paths with `\`, which Kaggle rejects with *"forbidden character in name"*. Use Python, which writes `/`. From `data/raw/LIMUC`:

```powershell
..\..\..\.venv\Scripts\python.exe -c "import zipfile,pathlib; z=zipfile.ZipFile('test_set.zip','w',zipfile.ZIP_DEFLATED); [z.write(p,p.as_posix()) for p in sorted(pathlib.Path('test_set').rglob('*')) if p.is_file()]; z.close()"
```

`train_and_validation_sets.zip` already uses `/` and needs no change.

- **Colab:** put the `UC_Vision_AI` folder (with only the content above) in Google Drive, under `MyDrive/UC_Vision_AI`.
- **Kaggle:** *Datasets* → *New Dataset*, then drop the same files. Keep the dataset **private**: LIMUC has its own licence. It becomes available under `/kaggle/input/<dataset-name>/`.

## 3. Notebook cells (Colab)

In Colab: *Runtime* → *Change runtime type* → **T4 GPU**.

```python
# Cell 1: check the GPU
!nvidia-smi
```

```python
# Cell 2: fetch the project from Google Drive
from google.colab import drive
drive.mount('/content/drive')

# Copy to Colab's local disk: reading the ZIP from Drive is very slow
!rsync -a --exclude 'models' /content/drive/MyDrive/UC_Vision_AI/ /content/UC_Vision_AI/
!mkdir -p /content/UC_Vision_AI/models
!cp /content/drive/MyDrive/UC_Vision_AI/models/*.pth /content/UC_Vision_AI/models/ 2>/dev/null || true
!cd /content/UC_Vision_AI/data/raw/LIMUC && unzip -q -o test_set.zip
!pip -q install iterative-stratification
```

```python
# Cell 3: quick check (1 minute)
%cd /content/UC_Vision_AI/src
!python train_ordinal.py --smoke
```

```python
# Cell 4: a real run (regularised ConvNeXt-Tiny at full resolution)
!python train_ordinal.py --backbone convnext_tiny --image-size 288 352 --batch-size 32 --epochs 15 \
    --backbone-lr 5e-5 --weight-decay 0.05 --drop-path 0.2 --name convnext_reg
```

```python
# Cell 5: SAVE to Drive (everything under /content is deleted when the session ends)
!mkdir -p /content/drive/MyDrive/UC_Vision_AI/models /content/drive/MyDrive/UC_Vision_AI/results
!cp /content/UC_Vision_AI/models/*.pth /content/drive/MyDrive/UC_Vision_AI/models/
!cp /content/UC_Vision_AI/results/* /content/drive/MyDrive/UC_Vision_AI/results/
```

## 4. Notebook cells (Kaggle)

In the right-hand panel: *Accelerator* → **GPU T4 x2** (or P100), then *Add Input* → your dataset. The complete notebook is `notebooks/kaggle_train.ipynb`; its setup cell is reproduced here.

**Kaggle often extracts uploaded ZIP files**, so `train_and_validation_sets.zip` may arrive as a folder. The code handles both: if the ZIP is missing, it reads the images from `data/raw/LIMUC/train_and_validation_sets/`.

```python
# Cell 1: set up the project in /kaggle/working (the only writable folder)
import glob, os, shutil, zipfile
INP = '/kaggle/input'                          # search every dataset added as input
UNZ = '/kaggle/working/_unzipped'              # ZIP files that Kaggle did not extract
W = '/kaggle/working/UC_Vision_AI'
LIMUC = f'{W}/data/raw/LIMUC'
os.makedirs(LIMUC, exist_ok=True); os.makedirs(f'{W}/models', exist_ok=True)

def search(pattern):                           # search everywhere (inputs + ZIPs extracted here)
    return sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True)
                  + glob.glob(f'{UNZ}/**/{pattern}', recursive=True), key=len)

def link(src, dst):                            # create a symlink; safe to rerun
    if os.path.islink(dst): os.remove(dst)
    os.symlink(src, dst)

# Small ZIPs left compressed (code, test set): extract them ourselves
for name in ['code_et_csv.zip', 'test_set.zip']:
    for z in search(name):
        if os.path.isfile(z): zipfile.ZipFile(z).extractall(UNZ)

# 1. Code + CSV
shutil.copytree(search('src')[0], f'{W}/src', dirs_exist_ok=True)
shutil.copytree(search('processed')[0], f'{W}/data/processed', dirs_exist_ok=True)

# 2. Training data: the ZIP as is, OR the folder extracted by Kaggle
z = [p for p in search('train_and_validation_sets.zip') if os.path.isfile(p)]
if z:
    link(z[0], f'{LIMUC}/train_and_validation_sets.zip')
else:
    d = [p for p in search('Mayo 0') if 'train_and_validation_sets' in p and 'test_set' not in p]
    link(os.path.dirname(d[0]), f'{LIMUC}/train_and_validation_sets')

# 3. Test set: a "test_set" folder containing "Mayo 0" ... "Mayo 3"
t = [p for p in search('test_set') if os.path.isdir(f'{p}/Mayo 0')]
if t: link(t[0], f'{LIMUC}/test_set')

# 4. Already trained models (optional, to compare or build an ensemble)
for m in search('*.pth'): shutil.copy(m, f'{W}/models/')
```

**Files for the Kaggle dataset** (one dataset or several; the cell searches everywhere):
- `kaggle_upload/code_et_csv.zip`: code and CSVs (about 190 KB);
- `data/raw/LIMUC/train_and_validation_sets.zip` (1.6 GB);
- `data/raw/LIMUC/test_set.zip`;
- optional: `models/*.pth`.

After changing the code locally, rebuild `code_et_csv.zip` and upload a new dataset version.

**Saving results:** only **Save Version → Save & Run All (Commit)** keeps the notebook *Output*. The last notebook cell moves the new `.pth` and `.csv` files to the root of `/kaggle/working` and deletes everything else, so each file appears only once and the Output stays small (about 335 MB for three ConvNeXt models).

## 5. What to try, in order

For every run, compare the **validation macro-F1** printed after each epoch, and the QWK. Do **not** use the test set to make choices: it is used **once, at the end**.

| # | Command | Idea | Outcome |
|---|---|---|---|
| 0 | `python train_ordinal.py --epochs 12 --name gpu_ref` | Reproduce ~0.72 validation on GPU | reference |
| 1 | `... --image-size 288 352 --name densenet_fullres` | Full resolution | +0–1 pt expected |
| 2 | `... --backbone convnext_tiny --image-size 288 352 --batch-size 32` | Modern backbone | overfits from epoch 2 (val 0.734, test 0.708) |
| 2b | `... --backbone convnext_tiny --image-size 288 352 --batch-size 32 --backbone-lr 5e-5 --weight-decay 0.05 --drop-path 0.2 --name convnext_reg` | Regularised ConvNeXt | **test 0.732** |
| 3 | `... --backbone efficientnet_v2_s --image-size 288 352 --batch-size 32` | Third architecture | not tested yet |
| 4 | Change `CDW_ALPHA` (1, 2, 3) and `CDW_WEIGHT` (0.5, 1, 2) at the top of `train_ordinal.py` | Tune the ordinal loss | +0–1 pt expected |
| 5 | Best setting with 3–5 seeds (`--seed 1`, `--seed 2`, ...) | Ensemble | +1 pt measured |
| 6 | Mix architectures in the ensemble | More diversity | **0.761 with 3 + 3 models** |

Ensembles can mix backbones, since each `.pth` stores its backbone and image size:

```python
!python evaluate_ordinal.py ordinal_best_model.pth convnext_reg_best_model.pth convnext_reg_s1_best_model.pth
```

**Realistic target:** about **0.76–0.78** test macro-F1. Beyond that, the errors overlap with disagreement between expert annotators (especially Mayo 0 vs 1).

## 6. Tips

- **Always give DenseNet runs a `--name`.** Without `--name` or `--seed`, the script writes `ordinal_best_model.pth` and **overwrites the best model**.
- **Log every run** (command + validation F1) in a table.
- **Change one thing at a time**, otherwise you cannot tell what helped.
- **GPU out of memory** ("CUDA out of memory"): halve `--batch-size`.
- **Low GPU utilisation** in `nvidia-smi`: image decoding is the bottleneck, which is normal on Colab (2 CPU cores).
- **ConvNeXt and EfficientNet are too slow to train on a CPU.** Train them on a GPU; evaluating them on a CPU is fine.
