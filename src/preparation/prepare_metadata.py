from pathlib import Path
import zipfile
import re
import csv

# Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parents[2]

ZIP_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "LIMUC"
    / "train_and_validation_sets.zip"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "limuc_metadata.csv"

# Lecture des métadonnées
records = []

pattern = re.compile(
    r"UC_patient_(\d+)_(\d+)\.bmp$"
)

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    for name in archive.namelist():

        if not name.lower().endswith(".bmp"):
            continue

        parts = name.split("/")

        if len(parts) < 2:
            continue

        mayo_folder = parts[-2]

        if mayo_folder not in [
            "Mayo 0",
            "Mayo 1",
            "Mayo 2",
            "Mayo 3"
        ]:
            continue

        match = pattern.search(parts[-1])

        if not match:
            continue

        patient_id = int(match.group(1))
        image_number = int(match.group(2))
        mayo_label = int(mayo_folder.split()[-1])

        records.append({
            "image_path": name,
            "patient_id": patient_id,
            "image_number": image_number,
            "mayo_label": mayo_label
        })

# Vérification
if len(records) != 9590:
    raise ValueError(
        f"Nombre inattendu d'images : {len(records)}"
    )

# Création du CSV
with open(
    OUTPUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image_path",
            "patient_id",
            "image_number",
            "mayo_label"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("Métadonnées créées avec succès !")
print("Nombre d'images :", len(records))
print("Nombre de patients :", len(
    set(row["patient_id"] for row in records)
))
print("Fichier :", OUTPUT_CSV)
