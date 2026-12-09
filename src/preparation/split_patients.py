from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# --------------------------------------------------
# 1. Chemins
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    PROJECT_DIR / "data" / "processed" / "limuc_metadata.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = OUTPUT_DIR / "train_metadata.csv"
VAL_PATH = OUTPUT_DIR / "validation_metadata.csv"

# --------------------------------------------------
# 2. Charger les métadonnées
# --------------------------------------------------

df = pd.read_csv(METADATA_PATH)

# --------------------------------------------------
# 3. Construire une ligne par patient
#    Chaque colonne Mayo indique si le patient
#    possède au moins une image de cette classe.
# --------------------------------------------------

patient_labels = (
    pd.crosstab(df["patient_id"], df["mayo_label"]) > 0
).astype(int)

# Garantir la présence des quatre classes
patient_labels = patient_labels.reindex(
    columns=[0, 1, 2, 3],
    fill_value=0
)

X = np.zeros((len(patient_labels), 1))
y = patient_labels.to_numpy()

# --------------------------------------------------
# 4. Séparation multilabel 80/20 par patient
# --------------------------------------------------

splitter = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(X, y)
)

train_patients = set(patient_labels.index[train_idx])
val_patients = set(patient_labels.index[val_idx])

# --------------------------------------------------
# 5. Affecter toutes les images de chaque patient
# --------------------------------------------------

train_df = df[df["patient_id"].isin(train_patients)].copy()
val_df = df[df["patient_id"].isin(val_patients)].copy()

# --------------------------------------------------
# 6. Vérification de l'absence de chevauchement
# --------------------------------------------------

overlap = train_patients & val_patients

if overlap:
    raise RuntimeError(
        f"Fuite de patients détectée : {sorted(overlap)}"
    )

assert len(train_df) + len(val_df) == len(df)

# --------------------------------------------------
# 7. Enregistrer les deux fichiers
# --------------------------------------------------

train_df.to_csv(TRAIN_PATH, index=False)
val_df.to_csv(VAL_PATH, index=False)

# --------------------------------------------------
# 8. Résultats
# --------------------------------------------------

print("\n--- SEPARATION TERMINEE ---")

print("Patients Train :", len(train_patients))
print("Patients Validation :", len(val_patients))

print("Images Train :", len(train_df))
print("Images Validation :", len(val_df))

print("\nRépartition des classes - TRAIN :")
print(train_df["mayo_label"].value_counts().sort_index())

print("\nRépartition des classes - VALIDATION :")
print(val_df["mayo_label"].value_counts().sort_index())

print("\nPatients communs :", len(overlap))

print("\nFichiers créés :")
print(TRAIN_PATH)
print(VAL_PATH)
