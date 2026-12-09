"""
=====================================================================
UC-VISION AI - MEILLEUR MODELE (Expérience 6 : "ordinal")
=====================================================================

But : prédire le score de Mayo endoscopique (0, 1, 2, 3) d'une image de
coloscopie de rectocolite hémorragique (dataset LIMUC).

Résultats obtenus (test set, 1686 images, 86 patients jamais vus) :
  * 1 modèle   : macro-F1 0.746 (avec seuils), QWK 0.870
  * ensemble 3 : macro-F1 0.748, QWK 0.877   (voir evaluate_ordinal.py)

Ce qui a fait passer le macro-F1 de ~0.67 (anciens essais) à ~0.75 :
  1. Perte ORDINALE (CE + CDW-CE) : les scores de Mayo sont ordonnés.
     Se tromper de 0 -> 3 doit coûter plus cher que 0 -> 1.
  2. Fine-tuning de TOUT DenseNet121 (BatchNorm compris), et non plus
     seulement le dernier bloc.
  3. Les images gardent leur format (352x288 -> 288x240) au lieu d'être
     écrasées en 224x224.
  4. Augmentations adaptées à l'endoscopie (pas d'orientation "normale"
     -> retournements et rotations).
  5. EMA : moyenne glissante des poids -> validation plus stable.
  6. Seuils de décision ordinaux réglés sur la validation puis sauvegardés
     avec le modèle (réutilisés tels quels sur le test).

Utilisation (depuis le dossier src/) :
  python train_ordinal.py                          # entraînement complet
  python train_ordinal.py --smoke                  # test rapide (64 images)
  python train_ordinal.py --seed 1 --epochs 12     # autre modèle pour l'ensemble
  python train_ordinal.py --backbone convnext_tiny --image-size 288 352 --batch-size 32   # (GPU)

Fonctionne sur CPU ou GPU (détection automatique). Sur GPU, la précision
mixte (AMP) est activée automatiquement.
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
# Tous les chemins sont relatifs au dossier UC_Vision_AI/, donc le projet
# peut être copié tel quel sur une autre machine (Colab, serveur GPU...).
# Les hyperparamètres ci-dessous sont ceux du meilleur résultat.
# =====================================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = PROJECT_DIR / "data" / "raw" / "LIMUC" / "train_and_validation_sets.zip"
if not ZIP_PATH.exists():
    # Pas de ZIP (ex. Kaggle l'a décompressé) : on lit les images dans le
    # dossier data/raw/LIMUC/train_and_validation_sets/ à la place.
    ZIP_PATH = ZIP_PATH.parent
TRAIN_CSV = PROJECT_DIR / "data" / "processed" / "train_metadata_clean.csv"
VAL_CSV = PROJECT_DIR / "data" / "processed" / "validation_metadata_clean.csv"

MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
BEST_MODEL_PATH = MODEL_DIR / "ordinal_best_model.pth"
HISTORY_PATH = RESULTS_DIR / "ordinal_history.csv"

NUM_CLASSES = 4              # Mayo 0, 1, 2, 3
IMAGE_SIZE = (240, 288)      # (hauteur, largeur) : garde le ratio natif 288x352
BATCH_SIZE = 16
NUM_EPOCHS = 25              # le meilleur modèle arrive vers l'époque 7-10
PATIENCE = 6                 # early stopping : arrêt après 6 époques sans progrès
WARMUP_EPOCHS = 1            # 1 époque de montée progressive du learning rate
BACKBONE_LR = 1e-4           # learning rate du DenseNet pré-entraîné
HEAD_LR = 1e-3               # learning rate du nouveau classifieur (10x plus grand)
WEIGHT_DECAY = 1e-4          # régularisation L2 (AdamW)
CDW_ALPHA = 2.0              # puissance de la distance entre classes dans CDW-CE
CDW_WEIGHT = 1.0             # perte = CE + CDW_WEIGHT * CDW-CE
EMA_DECAY = 0.999            # poids de la moyenne glissante des paramètres
SEED = 42                    # graine aléatoire (reproductibilité)

# Normalisation ImageNet : obligatoire car DenseNet a été pré-entraîné ainsi.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    """Fixe toutes les graines aléatoires pour des résultats reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =====================================================================
# 2. DONNEES
# ---------------------------------------------------------------------
# Train : augmentations aléatoires -> le modèle voit chaque image sous
#   une forme un peu différente à chaque époque (moins de sur-apprentissage).
#   - RandomResizedCrop : zoom/recadrage léger (75-100 % de l'image)
#   - Flips horizontal + vertical, rotation +-20° : une coloscopie n'a pas
#     d'orientation fixe, ces transformations ne changent pas le score Mayo.
#   - ColorJitter léger : variations d'éclairage entre endoscopes.
# Validation / test : AUCUNE augmentation, juste redimensionner + normaliser.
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
    """Crée les DataLoaders train/validation.

    Les images sont lues directement dans le ZIP LIMUC (voir dataset.py).
    Les CSV *_clean.csv contiennent le découpage PAR PATIENT (aucun patient
    n'est à la fois dans train et validation -> pas de fuite de données).
    En mode --smoke, on ne garde que 64 images pour vérifier que tout tourne.
    """
    train_ds = LIMUCDataset(TRAIN_CSV, ZIP_PATH, transform=make_train_transforms(image_size))
    val_ds = LIMUCDataset(VAL_CSV, ZIP_PATH, transform=make_val_transforms(image_size))
    if smoke:
        train_ds.metadata = train_ds.metadata.sample(64, random_state=SEED).reset_index(drop=True)
        val_ds.metadata = val_ds.metadata.sample(64, random_state=SEED).reset_index(drop=True)

    # num_workers : processus parallèles qui préparent les images pendant
    # que le modèle calcule (important sur GPU pour ne pas l'attendre).
    workers = 0 if smoke else min(4, os.cpu_count() or 1)
    common = dict(batch_size=batch_size, num_workers=workers,
                  persistent_workers=workers > 0, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    return train_loader, val_loader


# =====================================================================
# 3. MODELE ET FONCTION DE PERTE
# =====================================================================

BACKBONES = ["densenet121", "convnext_tiny", "efficientnet_v2_s"]


def create_model(backbone="densenet121", drop_path=None):
    """Réseau pré-entraîné sur ImageNet, dont on remplace la dernière couche
    (1000 classes ImageNet) par une couche à 4 classes Mayo.
    TOUT le réseau est entraîné.

    * densenet121       : le meilleur modèle actuel (rapide sur CPU).
    * convnext_tiny     : plus moderne et plus fort, à essayer sur GPU.
    * efficientnet_v2_s : alternative efficace, à essayer sur GPU.
    Dans les 3 cas, les couches "features" forment le backbone et la tête
    s'appelle "classifier" (utilisé pour les 2 learning rates).

    drop_path (ConvNeXt / EfficientNet) : "stochastic depth", probabilité de
    sauter des blocs entiers pendant l'entraînement -> anti sur-apprentissage.
    None = valeur par défaut de torchvision (0.1 ConvNeXt, 0.2 EfficientNet).
    Sans effet à l'évaluation : l'évaluation n'a donc pas besoin de la connaître.
    """
    extra = {} if drop_path is None else {"stochastic_depth_prob": drop_path}
    if backbone == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        # Dropout(0.3) : éteint 30 % des features à l'entraînement (anti sur-apprentissage)
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(model.classifier.in_features, NUM_CLASSES),
        )
    elif backbone == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT, **extra)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, NUM_CLASSES)
    elif backbone == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT, **extra)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    else:
        raise ValueError(f"backbone inconnu : {backbone} (choix : {BACKBONES})")
    return model


class OrdinalLoss(nn.Module):
    """Perte = CrossEntropy pondérée + CDW-CE (Class Distance Weighted CE).

    * CrossEntropy : apprend la bonne classe. Les poids de classe
      compensent le déséquilibre (beaucoup de Mayo 0, peu de Mayo 3).
      label_smoothing=0.05 évite que le modèle soit sur-confiant
      (utile car les annotations Mayo sont elles-mêmes incertaines).

    * CDW-CE : -somme_i |i - y|^alpha * log(1 - p_i)
      Pour chaque mauvaise classe i, on pénalise sa probabilité p_i, d'autant
      plus que i est LOIN de la vraie classe y. Ex. vraie classe Mayo 0 :
      mettre de la probabilité sur Mayo 3 coûte 3^2 = 9 fois plus que sur Mayo 1.
      -> Le modèle apprend que les scores sont ORDONNÉS.
    """

    def __init__(self, class_weights, alpha=CDW_ALPHA, cdw_weight=CDW_WEIGHT):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        self.alpha = alpha
        self.cdw_weight = cdw_weight
        # Matrice 4x4 des distances |i - j|^alpha entre classes
        idx = torch.arange(NUM_CLASSES, dtype=torch.float32)
        self.register_buffer("dist", (idx[None, :] - idx[:, None]).abs() ** alpha)

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1).clamp(max=1 - 1e-6)   # clamp : évite log(0)
        cdw = -(torch.log1p(-probs) * self.dist[target]).sum(dim=1).mean()
        return self.ce(logits, target) + self.cdw_weight * cdw


# =====================================================================
# 4. EVALUATION
# =====================================================================

@torch.no_grad()
def predict_probs(model, loader, device, tta=True):
    """Renvoie les probabilités des 4 classes pour chaque image.

    TTA (Test-Time Augmentation) : on prédit l'image originale + retournée
    horizontalement + retournée verticalement, puis on fait la moyenne.
    -> prédiction un peu plus robuste, sans réentraîner.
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
    """Métriques suivies :
    * accuracy           : % d'images bien classées (biaisé vers Mayo 0, majoritaire)
    * balanced_accuracy  : moyenne du rappel de chaque classe
    * macro_f1           : moyenne du F1 de chaque classe (métrique principale)
    * qwk                : kappa pondéré quadratique, métrique standard pour
                           les scores ordinaux (pénalise les grosses erreurs)
    """
    return {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, labels=list(range(NUM_CLASSES)),
                             average="macro", zero_division=0),
        "qwk": cohen_kappa_score(labels, preds, weights="quadratic"),
    }


def tune_thresholds(probs, labels):
    """Décision ordinale par seuils.

    Au lieu de prendre la classe la plus probable (argmax), on calcule le
    score Mayo "attendu" : E = 0*p0 + 1*p1 + 2*p2 + 3*p3  (entre 0 et 3),
    puis on le coupe avec 3 seuils t1 < t2 < t3 :
        E < t1 -> Mayo 0,  t1 <= E < t2 -> Mayo 1,  etc.
    On cherche (grille) les seuils qui maximisent le macro-F1 en VALIDATION.
    Ces seuils sont ensuite réutilisés tels quels sur le test.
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
    """Applique des seuils déjà réglés : probabilités -> score Mayo 0..3."""
    return np.digitize(probs @ np.arange(NUM_CLASSES), thresholds)


# =====================================================================
# 5. ENTRAINEMENT
# =====================================================================

def main():
    # ----- Arguments de la ligne de commande -----
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="test rapide sur 64 images, 1 époque")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="autre graine -> autre modèle pour l'ensemble")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    # Options surtout utiles sur GPU :
    parser.add_argument("--backbone", default="densenet121", choices=BACKBONES)
    parser.add_argument("--image-size", type=int, nargs=2, default=list(IMAGE_SIZE),
                        metavar=("H", "W"), help="ex. --image-size 288 352 (pleine résolution)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--name", default=None,
                        help="nom des fichiers de sortie (sinon choisi automatiquement)")
    # Réglages anti sur-apprentissage (surtout pour ConvNeXt) :
    parser.add_argument("--backbone-lr", type=float, default=BACKBONE_LR,
                        help="learning rate du backbone (ex. 5e-5 pour ConvNeXt)")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY,
                        help="régularisation AdamW (ex. 0.05 pour ConvNeXt)")
    parser.add_argument("--drop-path", type=float, default=None,
                        help="stochastic depth ConvNeXt/EfficientNet (ex. 0.2)")
    args = parser.parse_args()
    image_size = tuple(args.image_size)

    # Chaque expérience écrit dans ses propres fichiers (ne pas écraser le meilleur).
    global BEST_MODEL_PATH, HISTORY_PATH
    name = args.name
    if name is None and args.smoke:
        name = "smoke"                      # un test rapide n'écrase jamais un vrai modèle
    elif name is None and args.backbone != "densenet121":
        name = f"ordinal_{args.backbone}_seed{args.seed}"
    elif name is None and args.seed != SEED:
        name = f"ordinal_seed{args.seed}"
    if name is not None:
        BEST_MODEL_PATH = MODEL_DIR / f"{name}_best_model.pth"
        HISTORY_PATH = RESULTS_DIR / f"{name}_history.csv"

    # ----- Matériel : GPU si disponible, sinon tous les coeurs du CPU -----
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(args.smoke, image_size, args.batch_size)
    num_epochs = 1 if args.smoke else args.epochs

    # ----- Poids des classes -----
    # Racine carrée de l'inverse de la fréquence : compense le déséquilibre
    # sans exagérer (des poids "pleins" faisaient trop prédire Mayo 2).
    counts = (train_loader.dataset.metadata["mayo_label"]
              .value_counts().reindex(range(NUM_CLASSES), fill_value=1).values)
    class_weights = torch.tensor(np.sqrt(counts.sum() / (NUM_CLASSES * counts)),
                                 dtype=torch.float32)
    criterion = OrdinalLoss(class_weights).to(device)

    # ----- Modèle + EMA -----
    # L'EMA garde une moyenne glissante des poids (99.9 % ancien + 0.1 % nouveau
    # à chaque pas). C'est CE modèle moyenné qui est évalué et sauvegardé :
    # il est plus stable que les poids bruts, qui oscillent d'un batch à l'autre.
    #
    # Décroissance "avec échauffement" : decay = min(0.999, (1+n)/(10+n)),
    # n = nombre de mises à jour. Au début l'EMA suit vite le modèle, puis
    # devient de plus en plus lisse. Avec un decay fixe de 0.999, l'EMA
    # garde ~50 % des poids de DÉPART après 700 pas : c'est ce qui faisait
    # chuter ConvNeXt (batch 32 = peu de pas par époque) à l'époque 3.
    model = create_model(args.backbone, args.drop_path).to(device)

    def ema_avg(avg_param, param, num_averaged):
        decay = min(EMA_DECAY, (1 + float(num_averaged)) / (10 + float(num_averaged)))
        return decay * avg_param + (1 - decay) * param

    ema = AveragedModel(model, avg_fn=ema_avg, use_buffers=True)

    # ----- Optimiseur -----
    # AdamW avec 2 learning rates : petit pour le DenseNet pré-entraîné (on
    # l'ajuste doucement), plus grand pour le classifieur (appris de zéro).
    optimizer = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": args.backbone_lr},
        {"params": model.classifier.parameters(), "lr": HEAD_LR},
    ], weight_decay=args.weight_decay)

    # ----- Planning du learning rate (mis à jour à chaque batch) -----
    # Warmup : le LR monte de 0 à sa valeur pendant la 1re époque (évite de
    # "casser" les poids pré-entraînés au début), puis descente en cosinus
    # jusqu'à ~0 à la dernière époque.
    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch if not args.smoke else 1

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ----- Précision mixte (GPU uniquement) -----
    # Calculs en float16 -> ~2x plus rapide et moins de mémoire GPU.
    # Le GradScaler évite que les petits gradients deviennent 0 en float16.
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print("\n===================================")
    print("UC-VISION AI - EXPERIENCE 6 : ORDINAL")
    print("===================================")
    print("Device :", device)
    print("Backbone :", args.backbone, "| image :", image_size, "| batch :", args.batch_size)
    print("backbone LR :", args.backbone_lr, "| weight decay :", args.weight_decay,
          "| drop path :", args.drop_path)
    print("Images Train / Val :", len(train_loader.dataset), "/", len(val_loader.dataset))
    print("Class weights :", class_weights.numpy().round(3))

    best_f1, bad_epochs, history = -1.0, 0, []

    for epoch in range(num_epochs):
        t0 = time.perf_counter()

        # ----- Phase d'entraînement : une passe sur toutes les images -----
        model.train()
        running = 0.0
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)          # remet les gradients à 0
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)                     # prédiction
            loss = criterion(logits.float(), labels)       # erreur
            scaler.scale(loss).backward()                  # gradients
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # limite les gradients extrêmes
            scaler.step(optimizer)                         # mise à jour des poids
            scaler.update()
            scheduler.step()                               # nouveau learning rate
            ema.update_parameters(model)                   # mise à jour de la moyenne EMA
            running += loss.item() * images.size(0)
            if step % 100 == 0:
                print(f"  step {step}/{steps_per_epoch} loss {loss.item():.4f}", flush=True)
        train_loss = running / (steps_per_epoch * args.batch_size)

        # ----- Phase de validation -----
        # Les 2 premières époques, l'EMA est encore proche des poids initiaux :
        # on évalue donc les poids bruts. Ensuite, on évalue le modèle EMA.
        eval_model = ema.module if epoch >= 2 or args.smoke else model
        probs, labels = predict_probs(eval_model, val_loader, device)
        m = metrics(labels, probs.argmax(1))
        thresholds, thr_f1 = tune_thresholds(probs, labels)

        # ----- Historique (un CSV mis à jour à chaque époque) -----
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

        # ----- Sauvegarde du meilleur modèle + early stopping -----
        # Le choix se fait sur le macro-F1 argmax : le F1 "avec seuils" est
        # optimiste (seuils réglés sur ces mêmes images), il ne doit pas
        # servir à choisir le modèle.
        if m["macro_f1"] > best_f1:
            best_f1, bad_epochs = m["macro_f1"], 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": copy.deepcopy(eval_model.state_dict()),
                "thresholds": thresholds,      # seuils à réutiliser sur le test
                "image_size": image_size,      # relus par evaluate_ordinal.py
                "backbone": args.backbone,
                **{k: float(v) for k, v in m.items()},  # floats Python (pas numpy)
            }, BEST_MODEL_PATH)
            print("Meilleur modèle sauvegardé !")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping.")
                break

    print("\nMeilleur Macro-F1 (argmax) :", round(best_f1, 4))
    print("Modèle :", BEST_MODEL_PATH)


# Indispensable sous Windows quand num_workers > 0 : sinon chaque processus
# de chargement relancerait l'entraînement.
if __name__ == "__main__":
    main()
