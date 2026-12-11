"""
Ordinal Mayo score classifier (experiment 6, "ordinal").

Goal: predict the Mayo endoscopic subscore (0, 1, 2, 3) of a colonoscopy
image of ulcerative colitis (LIMUC dataset).

Test-set results (1,686 images, 86 unseen patients):
  * single DenseNet121          : macro-F1 0.746 (thresholds), QWK 0.870
  * 3 DenseNet121 + 3 ConvNeXt  : macro-F1 0.761, QWK 0.880 (see evaluate_ordinal.py)

What raised macro-F1 from ~0.67 (legacy experiments) to ~0.75:
  1. ORDINAL loss (CE + CDW-CE): Mayo grades are ordered, so predicting
     3 for a true 0 must cost more than predicting 1.
  2. Fine-tuning the WHOLE network (BatchNorm included), not only the
     last block.
  3. Images keep their aspect ratio (352x288 -> 288x240) instead of being
     squashed to 224x224.
  4. Augmentation suited to endoscopy (no canonical orientation, so flips
     and rotations are safe).
  5. EMA: moving average of the weights, for a more stable validation.
  6. Ordinal decision thresholds tuned on validation and saved with the
     model (reused unchanged on the test set).

Usage (from the src/ folder):
  python train_ordinal.py                          # full training
  python train_ordinal.py --smoke                  # quick check (64 images)
  python train_ordinal.py --seed 1 --epochs 12     # another ensemble member
  python train_ordinal.py --backbone convnext_tiny --image-size 288 352 --batch-size 32   # (GPU)

Runs on CPU or GPU (detected automatically). On GPU, automatic mixed
precision (AMP) is enabled.
"""

from pathlib import Path
import argparse
import copy
import itertools
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, cohen_kappa_score,
)

from dataset import LIMUCDataset


# =====================================================================
# 1. CONFIGURATION
# ---------------------------------------------------------------------
# All paths are relative to the UC_Vision_AI/ folder, so the project can
# be copied as is to another machine (Colab, GPU server, ...).
# The hyperparameters below are those of the best result.
# =====================================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_DIR / "data" / "raw" / "LIMUC" / "train_and_validation_sets.zip"
if not ZIP_PATH.exists():
    # No ZIP (e.g. Kaggle extracted it): read the images from the
    # data/raw/LIMUC/train_and_validation_sets/ folder instead.
    ZIP_PATH = ZIP_PATH.parent
TRAIN_CSV = PROJECT_DIR / "data" / "processed" / "train_metadata_clean.csv"
VAL_CSV = PROJECT_DIR / "data" / "processed" / "validation_metadata_clean.csv"

MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
BEST_MODEL_PATH = MODEL_DIR / "ordinal_best_model.pth"
HISTORY_PATH = RESULTS_DIR / "ordinal_history.csv"

NUM_CLASSES = 4              # Mayo 0, 1, 2, 3
IMAGE_SIZE = (240, 288)      # (height, width): keeps the native 288x352 ratio
BATCH_SIZE = 16
NUM_EPOCHS = 25              # the best checkpoint usually comes around epoch 7-10
PATIENCE = 6                 # early stopping after 6 epochs without improvement
WARMUP_EPOCHS = 1            # 1 epoch of linear learning-rate warm-up
BACKBONE_LR = 1e-4           # learning rate of the pretrained backbone
HEAD_LR = 1e-3               # learning rate of the new classifier (10x larger)
WEIGHT_DECAY = 1e-4          # L2 regularisation (AdamW)
CDW_ALPHA = 2.0              # power of the class distance in CDW-CE
CDW_WEIGHT = 1.0             # loss = CE + CDW_WEIGHT * CDW-CE
EMA_DECAY = 0.999            # maximum decay of the weight moving average
SEED = 42                    # random seed (reproducibility)

# ImageNet normalisation: required because the backbones were pretrained with it.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    """Fix every random seed for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =====================================================================
# 2. DATA
# ---------------------------------------------------------------------
# Train: random augmentation, so the model sees each image slightly
#   differently at every epoch (less overfitting).
#   - RandomResizedCrop: light zoom/crop (75-100% of the image)
#   - Horizontal + vertical flips, +-20° rotation: a colonoscopy frame has
#     no fixed orientation, and these do not change the Mayo grade.
#   - Light ColorJitter: lighting differences between endoscopes.
# Validation / test: NO augmentation, only resize + normalise.
# =====================================================================

def make_train_transforms(image_size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(1.1, 1.35)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def make_val_transforms(image_size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


val_transforms = make_val_transforms()


def build_loaders(smoke=False, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE):
    """Create the train/validation DataLoaders.

    Images are read directly from the LIMUC ZIP (see dataset.py).
    The *_clean.csv files hold the split BY PATIENT (no patient appears in
    both train and validation, so there is no data leakage).
    With --smoke, only 64 images are kept to check that everything runs.
    """
    train_ds = LIMUCDataset(TRAIN_CSV, ZIP_PATH, transform=make_train_transforms(image_size))
    val_ds = LIMUCDataset(VAL_CSV, ZIP_PATH, transform=make_val_transforms(image_size))
    if smoke:
        train_ds.metadata = train_ds.metadata.sample(64, random_state=SEED).reset_index(drop=True)
        val_ds.metadata = val_ds.metadata.sample(64, random_state=SEED).reset_index(drop=True)

    # num_workers: background processes that prepare images while the model
    # computes (important on GPU so that it does not wait for data).
    workers = 0 if smoke else min(4, os.cpu_count() or 1)
    common = dict(batch_size=batch_size, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader


# =====================================================================
# 3. MODEL AND LOSS
# =====================================================================

BACKBONES = ["densenet121", "convnext_tiny", "efficientnet_v2_s"]


def create_model(backbone="densenet121", drop_path=None, pretrained=True):
    """ImageNet-pretrained network whose last layer (1000 ImageNet classes)
    is replaced by a 4-class Mayo layer. The WHOLE network is trained.

    * densenet121       : fast on CPU.
    * convnext_tiny     : more modern and stronger, trained on GPU.
    * efficientnet_v2_s : alternative, not tested yet.
    In all three cases the "features" layers form the backbone and the head
    is called "classifier" (used for the two learning rates).

    drop_path (ConvNeXt / EfficientNet): stochastic depth, the probability of
    skipping whole residual blocks during training, against overfitting.
    None = torchvision default (0.1 ConvNeXt, 0.2 EfficientNet). It has no
    effect at inference, so evaluation does not need to know it.

    pretrained=False skips downloading the ImageNet weights: use it when a
    trained checkpoint is loaded right after (evaluation, web interface).
    """
    extra = {} if drop_path is None else {"stochastic_depth_prob": drop_path}
    pick = lambda w: w.DEFAULT if pretrained else None   # noqa: E731
    if backbone == "densenet121":
        model = models.densenet121(weights=pick(models.DenseNet121_Weights))
        # Dropout(0.3): drops 30% of the features during training (against overfitting)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier.in_features, NUM_CLASSES),
        )
    elif backbone == "convnext_tiny":
        model = models.convnext_tiny(weights=pick(models.ConvNeXt_Tiny_Weights), **extra)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    elif backbone == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=pick(models.EfficientNet_V2_S_Weights), **extra)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    else:
        raise ValueError(f"unknown backbone: {backbone} (choices: {BACKBONES})")
    return model


class OrdinalLoss(nn.Module):
    """Loss = weighted cross-entropy + CDW-CE (class distance weighted CE).

    * Cross-entropy learns the right class. Class weights compensate for the
      imbalance (many Mayo 0, few Mayo 3). label_smoothing=0.05 prevents
      over-confidence (useful because Mayo annotations are themselves noisy).

    * CDW-CE: -sum_i |i - y|^alpha * log(1 - p_i)
      Every wrong class i has its probability p_i penalised, more strongly the
      FARTHER i is from the true class y. E.g. for a true Mayo 0, probability
      on Mayo 3 costs 3^2 = 9 times more than on Mayo 1.
      -> The model learns that the grades are ORDERED.
    """

    def __init__(self, class_weights, alpha=CDW_ALPHA, cdw_weight=CDW_WEIGHT):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        self.alpha = alpha
        self.cdw_weight = cdw_weight
        # 4x4 matrix of class distances |i - j|^alpha
        idx = torch.arange(NUM_CLASSES, dtype=torch.float32)
        self.register_buffer("dist", (idx[None, :] - idx[:, None]).abs() ** alpha)

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1).clamp(max=1 - 1e-6)   # clamp: avoid log(0)
        cdw = -(torch.log1p(-probs) * self.dist[target]).sum(dim=1).mean()
        return self.ce(logits, target) + self.cdw_weight * cdw


# =====================================================================
# 4. EVALUATION
# =====================================================================

@torch.no_grad()
def predict_probs(model, loader, device, tta=True):
    """Return the 4 class probabilities for every image.

    TTA (test-time augmentation): predict the original image, its horizontal
    flip and its vertical flip, then average. Slightly more robust predictions
    without retraining.
    """
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        probs = F.softmax(model(images), dim=1)
        if tta:
            probs = (probs + F.softmax(model(torch.flip(images, dims=[3])), dim=1)
                     + F.softmax(model(torch.flip(images, dims=[2])), dim=1)) / 3
        all_probs.append(probs.cpu())
        all_labels.append(labels)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def metrics(labels, preds):
    """Tracked metrics:
    * accuracy           : share of correct images (biased towards the majority Mayo 0)
    * balanced_accuracy  : mean per-class recall
    * macro_f1           : mean per-class F1 (main metric)
    * qwk                : quadratic weighted kappa, the standard metric for
                           ordinal scores (penalises large errors)
    """
    return {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, labels=list(range(NUM_CLASSES)),
                             average="macro", zero_division=0),
        "qwk": cohen_kappa_score(labels, preds, weights="quadratic"),
    }


def tune_thresholds(probs, labels):
    """Ordinal decision by thresholds.

    Instead of taking the most probable class (argmax), compute the expected
    Mayo grade E = 0*p0 + 1*p1 + 2*p2 + 3*p3 (between 0 and 3) and cut it
    with 3 thresholds t1 < t2 < t3:
        E < t1 -> Mayo 0,  t1 <= E < t2 -> Mayo 1,  etc.
    A grid search finds the thresholds that maximise VALIDATION macro-F1.
    They are then reused unchanged on the test set.
    """
    score = probs @ np.arange(NUM_CLASSES)
    best_f1, best_t = -1.0, (0.5, 1.5, 2.5)
    for t in itertools.product(np.arange(0.3, 0.95, 0.05),
                               np.arange(1.1, 1.95, 0.05),
                               np.arange(2.1, 2.95, 0.05)):
        f1 = f1_score(labels, np.digitize(score, t), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return [round(float(x), 3) for x in best_t], best_f1


def apply_thresholds(probs, thresholds):
    """Apply already tuned thresholds: probabilities -> Mayo grade 0..3."""
    return np.digitize(probs @ np.arange(NUM_CLASSES), thresholds)


# =====================================================================
# 5. TRAINING
# =====================================================================

def main():
    # ----- Command-line arguments -----
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="quick check on 64 images, 1 epoch")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="another seed gives another ensemble member")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    # Options mostly useful on GPU:
    parser.add_argument("--backbone", default="densenet121", choices=BACKBONES)
    parser.add_argument("--image-size", type=int, nargs=2, default=list(IMAGE_SIZE),
                        metavar=("H", "W"), help="e.g. --image-size 288 352 (full resolution)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--name", default=None,
                        help="name of the output files (chosen automatically otherwise)")
    # Regularisation settings (mostly for ConvNeXt):
    parser.add_argument("--backbone-lr", type=float, default=BACKBONE_LR,
                        help="backbone learning rate (e.g. 5e-5 for ConvNeXt)")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY,
                        help="AdamW weight decay (e.g. 0.05 for ConvNeXt)")
    parser.add_argument("--drop-path", type=float, default=None,
                        help="stochastic depth for ConvNeXt/EfficientNet (e.g. 0.2)")
    args = parser.parse_args()
    image_size = tuple(args.image_size)

    # Every experiment writes its own files (never overwrite the best model).
    global BEST_MODEL_PATH, HISTORY_PATH
    name = args.name
    if name is None and args.smoke:
        name = "smoke"                      # a quick check never overwrites a real model
    elif name is None and args.backbone != "densenet121":
        name = f"ordinal_{args.backbone}_seed{args.seed}"
    elif name is None and args.seed != SEED:
        name = f"ordinal_seed{args.seed}"
    if name is not None:
        BEST_MODEL_PATH = MODEL_DIR / f"{name}_best_model.pth"
        HISTORY_PATH = RESULTS_DIR / f"{name}_history.csv"

    # ----- Hardware: GPU if available, otherwise every CPU core -----
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(args.smoke, image_size, args.batch_size)
    num_epochs = 1 if args.smoke else args.epochs

    # ----- Class weights -----
    # Square root of the inverse frequency: compensates the imbalance without
    # overdoing it (full inverse weights over-predicted Mayo 2).
    counts = (train_loader.dataset.metadata["mayo_label"]
              .value_counts().reindex(range(NUM_CLASSES), fill_value=1).values)
    class_weights = torch.tensor(np.sqrt(counts.sum() / (NUM_CLASSES * counts)),
                                 dtype=torch.float32)
    criterion = OrdinalLoss(class_weights).to(device)

    # ----- Model + EMA -----
    # The EMA keeps a moving average of the weights (99.9% old + 0.1% new at
    # every step). THIS averaged model is evaluated and saved: it is more stable
    # than the raw weights, which oscillate from batch to batch.
    #
    # Decay with warm-up: decay = min(0.999, (1+n)/(10+n)), n = number of
    # updates. Early on the EMA follows the model closely, then becomes
    # smoother. With a fixed 0.999 decay the EMA still holds ~50% of the
    # INITIAL weights after 700 steps, which made ConvNeXt (batch 32 = few
    # steps per epoch) collapse at epoch 3.
    model = create_model(args.backbone, args.drop_path).to(device)

    def ema_avg(avg_param, param, num_averaged):
        decay = min(EMA_DECAY, (1 + float(num_averaged)) / (10 + float(num_averaged)))
        return decay * avg_param + (1 - decay) * param

    ema = AveragedModel(model, avg_fn=ema_avg, use_buffers=True)

    # ----- Optimiser -----
    # AdamW with two learning rates: small for the pretrained backbone (gentle
    # adjustment), larger for the classifier (learned from scratch).
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": args.backbone_lr},
        {"params": model.classifier.parameters(), "lr": HEAD_LR},
    ], weight_decay=args.weight_decay)

    # ----- Learning-rate schedule (updated every batch) -----
    # Warm-up: the LR rises from 0 to its value during the first epoch (avoids
    # damaging the pretrained weights early), then cosine decay to ~0 at the
    # last epoch.
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch if not args.smoke else 1

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----- Mixed precision (GPU only) -----
    # float16 computation: ~2x faster and less GPU memory.
    # The GradScaler keeps small gradients from underflowing to 0 in float16.
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("\n===================================")
    print("UC-VISION - EXPERIMENT 6: ORDINAL")
    print("===================================")
    print("Device:", device)
    print("Backbone:", args.backbone, "| image:", image_size, "| batch:", args.batch_size)
    print("Backbone LR:", args.backbone_lr, "| weight decay:", args.weight_decay,
          "| drop path:", args.drop_path)
    print("Train / val images:", len(train_loader.dataset), "/", len(val_loader.dataset))
    print("Class weights:", class_weights.numpy().round(3))

    best_f1, bad_epochs, history = -1.0, 0, []

    for epoch in range(num_epochs):
        t0 = time.perf_counter()

        # ----- Training phase: one pass over every image -----
        model.train()
        running = 0.0
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)          # reset gradients
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)                     # forward pass
            loss = criterion(logits.float(), labels)       # loss
            scaler.scale(loss).backward()                  # gradients
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # clip extreme gradients
            scaler.step(optimizer)                         # weight update
            scaler.update()
            scheduler.step()                               # new learning rate
            ema.update_parameters(model)                   # EMA update
            running += loss.item() * images.size(0)
            if step % 100 == 0:
                print(f"  step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
        train_loss = running / (steps_per_epoch * args.batch_size)

        # ----- Validation phase -----
        # During the first two epochs the EMA is still close to the initial
        # weights, so the raw weights are evaluated. Afterwards, the EMA model.
        eval_model = ema.module if epoch >= 2 or args.smoke else model
        probs, labels = predict_probs(eval_model, val_loader, device)
        m = metrics(labels, probs.argmax(1))
        thresholds, thr_f1 = tune_thresholds(probs, labels)

        # ----- History (a CSV updated after every epoch) -----
        row = {"epoch": epoch + 1, "train_loss": train_loss, **m,
               "macro_f1_thresholds": thr_f1, "thresholds": thresholds,
               "epoch_time_minutes": (time.perf_counter() - t0) / 60}
        history.append(row)
        pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

        print(f"\nEpoch {epoch + 1}/{num_epochs}  loss {train_loss:.4f}  "
              f"acc {m['accuracy']:.4f}  bal_acc {m['balanced_accuracy']:.4f}  "
              f"F1 {m['macro_f1']:.4f}  QWK {m['qwk']:.4f}  "
              f"F1(thr) {thr_f1:.4f} {thresholds}  {row['epoch_time_minutes']:.1f} min")
        print(confusion_matrix(labels, probs.argmax(1), labels=list(range(NUM_CLASSES))))

        # ----- Save the best model + early stopping -----
        # Selection uses argmax macro-F1: the thresholded F1 is optimistic
        # (thresholds tuned on these same images) and must not drive the choice.
        if m["macro_f1"] > best_f1:
            best_f1, bad_epochs = m["macro_f1"], 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": copy.deepcopy(eval_model.state_dict()),
                "thresholds": thresholds,      # thresholds reused on the test set
                "image_size": image_size,      # read back by evaluate_ordinal.py
                "backbone": args.backbone,
                **{k: float(v) for k, v in m.items()},  # Python floats (not numpy)
            }, BEST_MODEL_PATH)
            print("Best model saved.")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.")
                break

    print("\nBest macro-F1 (argmax):", round(best_f1, 4))
    print("Model:", BEST_MODEL_PATH)


# Required on Windows when num_workers > 0: otherwise every loader process
# would start the training again.
if __name__ == "__main__":
    main()
