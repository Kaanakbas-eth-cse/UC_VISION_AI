from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "processed"

splits = {
    "TRAIN": (
        "train_metadata.csv",
        "train_metadata_clean.csv"
    ),
    "VALIDATION": (
        "validation_metadata.csv",
        "validation_metadata_clean.csv"
    )
}

for name, (original_file, clean_file) in splits.items():

    original = pd.read_csv(DATA_DIR / original_file)
    clean = pd.read_csv(DATA_DIR / clean_file)

    print(f"\n========== {name} ==========")

    print("Original images:", len(original))
    print("Clean images:", len(clean))
    print("Rows removed:", len(original) - len(clean))

    print("\nOriginal distribution:")
    print(original["mayo_label"].value_counts().sort_index())

    print("\nClean distribution:")
    print(clean["mayo_label"].value_counts().sort_index())

    print("\nOriginal patients:", original["patient_id"].nunique())
    print("Clean patients:", clean["patient_id"].nunique())

    print("Duplicate patient/image keys in the clean file:",
          clean.duplicated(["patient_id", "image_number"]).sum())

    print("Missing labels:", clean["mayo_label"].isna().sum())

# Check the patient split
train = pd.read_csv(DATA_DIR / "train_metadata_clean.csv")
validation = pd.read_csv(DATA_DIR / "validation_metadata_clean.csv")

train_patients = set(train["patient_id"])
val_patients = set(validation["patient_id"])

overlap = train_patients.intersection(val_patients)

print("\n========== PATIENT SPLIT ==========")
print("Train patients:", len(train_patients))
print("Validation patients:", len(val_patients))
print("Shared patients:", len(overlap))
print("Result:", "OK" if len(overlap) == 0 else "ERROR")

print("\nCHECK DONE")