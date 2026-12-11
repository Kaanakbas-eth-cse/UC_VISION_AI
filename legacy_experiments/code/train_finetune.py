from pathlib import Path
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

from data_loaders import train_loader, val_loader
from model_finetune import create_finetune_model


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_DIR / "legacy_experiments" / "models"
RESULTS_DIR = PROJECT_DIR / "legacy_experiments" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Fichiers propres à l'expérience 2
BEST_MODEL_PATH = MODEL_DIR / "finetune_best_model.pth"
CHECKPOINT_PATH = MODEL_DIR / "finetune_checkpoint.pth"
HISTORY_PATH = RESULTS_DIR / "finetune_history.csv"

DEVICE = torch.device("cpu")

torch.set_num_threads(2)

NUM_EPOCHS = 15
PATIENCE = 4

BACKBONE_LR = 0.00001
CLASSIFIER_LR = 0.0001

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==========================================
# 2. CREATION DU MODELE
# ==========================================

print("\nChargement de DenseNet121 Fine-tuning...")

model = create_finetune_model(num_classes=4)
model = model.to(DEVICE)

# Deux groupes de paramètres avec deux learning rates
optimizer = torch.optim.Adam([
    {
        "params": list(model.features.denseblock4.parameters())
                  + list(model.features.norm5.parameters()),
        "lr": BACKBONE_LR
    },
    {
        "params": model.classifier.parameters(),
        "lr": CLASSIFIER_LR
    }
])

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ==========================================
# 3. PONDERATION DES CLASSES
# ==========================================

train_labels = train_loader.dataset.metadata["mayo_label"]

class_counts = (
    train_labels.value_counts()
    .reindex([0, 1, 2, 3], fill_value=0)
)

if (class_counts == 0).any():
    raise ValueError("Une classe Mayo est absente du Train.")

class_weights = len(train_labels) / (4 * class_counts)

class_weights = torch.tensor(
    class_weights.values,
    dtype=torch.float32,
    device=DEVICE
)

criterion_train = nn.CrossEntropyLoss(
    weight=class_weights
)

criterion_val = nn.CrossEntropyLoss()

print("\nPondération des classes :")
print(class_weights)


# ==========================================
# 4. FONCTION DE SAUVEGARDE
# ==========================================

def save_checkpoint(data, path):

    temporary_path = path.with_name(path.name + ".tmp")

    torch.save(data, temporary_path)

    os.replace(temporary_path, path)


# ==========================================
# 5. INITIALISATION ET REPRISE
# ==========================================

best_f1 = -1.0
epochs_without_improvement = 0
history = []
start_epoch = 0

if CHECKPOINT_PATH.exists():

    print("\nCheckpoint Fine-tuning détecté.")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    # Ne pas reprendre un entraînement déjà terminé
    if checkpoint.get("training_complete", False):
        raise SystemExit(
            "Cette expérience est déjà terminée. "
            "Les fichiers existants sont conservés."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    best_f1 = checkpoint["best_f1"]
    epochs_without_improvement = checkpoint["epochs_without_improvement"]
    history = checkpoint["history"]
    start_epoch = checkpoint["epoch"]

    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])

    print("Reprise à l'époque :", start_epoch + 1)

else:

    print("\nNouvel entraînement Fine-tuning.")


print("\n===================================")
print("UC-VISION AI - EXPERIENCE 2")
print("DENSENET121 FINE-TUNING")
print("===================================")

print("Device :", DEVICE)
print("Images Train :", len(train_loader.dataset))
print("Images Validation :", len(val_loader.dataset))
print("Nombre maximal d'époques :", NUM_EPOCHS)
print("Learning rate DenseNet :", BACKBONE_LR)
print("Learning rate Classifier :", CLASSIFIER_LR)


# ==========================================
# 6. BOUCLE D'ENTRAINEMENT
# ==========================================

for epoch in range(start_epoch, NUM_EPOCHS):

    epoch_start = time.perf_counter()

    # ----- TRAIN -----

    model.train()

    # Conserver les statistiques BatchNorm pré-entraînées.
    # Les gradients du dernier bloc restent actifs.
    model.features.eval()

    train_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion_train(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

    train_loss /= len(train_loader.dataset)


    # ----- VALIDATION -----

    model.eval()

    val_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion_val(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(val_loader.dataset)


    # ----- METRIQUES -----

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3]
    )


    # ----- RESULTATS -----

    epoch_time = time.perf_counter() - epoch_start

    print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
    print(f"Train Loss : {train_loss:.4f}")
    print(f"Validation Loss : {val_loss:.4f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Balanced Accuracy : {balanced_accuracy:.4f}")
    print(f"Macro-F1 : {macro_f1:.4f}")
    print(f"Temps : {epoch_time / 60:.2f} minutes")

    print("Matrice de confusion :")
    print(matrix)


    # ----- HISTORIQUE -----

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "epoch_time_minutes": epoch_time / 60
    })

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )


    # ----- SCHEDULER -----

    scheduler.step(macro_f1)


    # ----- MEILLEUR MODELE -----

    if macro_f1 > best_f1:

        best_f1 = macro_f1
        epochs_without_improvement = 0

        best_model = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy
        }

        save_checkpoint(best_model, BEST_MODEL_PATH)

        print("Meilleur modèle Fine-tuning sauvegardé !")

    else:

        epochs_without_improvement += 1


    # ----- CHECKPOINT COMPLET -----

    checkpoint = {
        "epoch": epoch + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_f1": best_f1,
        "epochs_without_improvement": epochs_without_improvement,
        "history": history,
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "training_complete": False
    }

    save_checkpoint(checkpoint, CHECKPOINT_PATH)

    print("Checkpoint sauvegardé.")
    print("Meilleur Macro-F1 :", round(best_f1, 4))


    # ----- EARLY STOPPING -----

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly Stopping activé.")
        print("Arrêt anticipé de l'entraînement.")
        break


# ==========================================
# 7. FIN
# ==========================================

# Marquer l'expérience comme terminée pour éviter
# une reprise accidentelle lors d'une nouvelle exécution.
checkpoint["training_complete"] = True
save_checkpoint(checkpoint, CHECKPOINT_PATH)

print("\n===================================")
print("EXPERIENCE 2 TERMINEE")
print("===================================")

print("Meilleur Macro-F1 :", round(best_f1, 4))
print("Meilleur modèle :", BEST_MODEL_PATH)
print("Dernier checkpoint :", CHECKPOINT_PATH)
print("Historique :", HISTORY_PATH)
