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

    print("Images originales :", len(original))
    print("Images nettoyées :", len(clean))
    print("Lignes supprimées :", len(original) - len(clean))

    print("\nRépartition originale :")
    print(original["mayo_label"].value_counts().sort_index())

    print("\nRépartition nettoyée :")
    print(clean["mayo_label"].value_counts().sort_index())

    print("\nPatients originaux :", original["patient_id"].nunique())
    print("Patients nettoyés :", clean["patient_id"].nunique())

    print("Doublons de clés patient/image dans le fichier nettoyé :",
          clean.duplicated(["patient_id", "image_number"]).sum())

    print("Labels manquants :", clean["mayo_label"].isna().sum())

# Vérification de la séparation des patients
train = pd.read_csv(DATA_DIR / "train_metadata_clean.csv")
validation = pd.read_csv(DATA_DIR / "validation_metadata_clean.csv")

train_patients = set(train["patient_id"])
val_patients = set(validation["patient_id"])

overlap = train_patients.intersection(val_patients)

print("\n========== SEPARATION DES PATIENTS ==========")
print("Patients Train :", len(train_patients))
print("Patients Validation :", len(val_patients))
print("Patients communs :", len(overlap))
print("Résultat :", "OK" if len(overlap) == 0 else "ERREUR")

print("\nVERIFICATION TERMINEE")