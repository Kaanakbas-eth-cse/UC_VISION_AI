from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# --------------------------------------------------
# 1. Paths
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
# 2. Load the metadata
# --------------------------------------------------

df = pd.read_csv(METADATA_PATH)

# --------------------------------------------------
# 3. One row per patient
#    Each Mayo column tells whether the patient
#    has at least one image of that class.
# --------------------------------------------------

patient_labels = (
    pd.crosstab(df["patient_id"], df["mayo_label"]) > 0
).astype(int)

# Make sure all four classes are present
patient_labels = patient_labels.reindex(
    columns=[0, 1, 2, 3],
    fill_value=0
)

X = np.zeros((len(patient_labels), 1))
y = patient_labels.to_numpy()

# --------------------------------------------------
# 4. Multilabel-stratified 80/20 split by patient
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
# 5. Assign all images of each patient
# --------------------------------------------------

train_df = df[df["patient_id"].isin(train_patients)].copy()
val_df = df[df["patient_id"].isin(val_patients)].copy()

# --------------------------------------------------
# 6. Check that no patient overlaps
# --------------------------------------------------

overlap = train_patients & val_patients

if overlap:
    raise RuntimeError(
        f"Patient leakage detected: {sorted(overlap)}"
    )

assert len(train_df) + len(val_df) == len(df)

# --------------------------------------------------
# 7. Save both files
# --------------------------------------------------

train_df.to_csv(TRAIN_PATH, index=False)
val_df.to_csv(VAL_PATH, index=False)

# --------------------------------------------------
# 8. Results
# --------------------------------------------------

print("\n--- SPLIT DONE ---")

print("Train patients:", len(train_patients))
print("Validation patients:", len(val_patients))

print("Train images:", len(train_df))
print("Validation images:", len(val_df))

print("\nClass distribution - TRAIN:")
print(train_df["mayo_label"].value_counts().sort_index())

print("\nClass distribution - VALIDATION:")
print(val_df["mayo_label"].value_counts().sort_index())

print("\nShared patients:", len(overlap))

print("\nFiles written:")
print(TRAIN_PATH)
print(VAL_PATH)
