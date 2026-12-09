from pathlib import Path
from io import BytesIO
import zipfile
import hashlib
from collections import Counter, defaultdict

import pandas as pd
from PIL import Image


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

ZIP_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "LIMUC"
    / "train_and_validation_sets.zip"
)

CSV_FILES = [
    PROJECT_DIR / "data" / "processed" / "train_metadata.csv",
    PROJECT_DIR / "data" / "processed" / "validation_metadata.csv"
]


# ==========================================
# AUDIT DU DATASET
# ==========================================

def main():

    # Charger les métadonnées Train et Validation
    metadata = pd.concat(
        [pd.read_csv(path) for path in CSV_FILES],
        ignore_index=True
    )

    dimensions = Counter()
    formats = Counter()

    classes_dimensions = defaultdict(Counter)

    corrupted = []
    hashes = {}
    duplicates = []

    print("========== AUDIT DU DATASET ==========")
    print("Nombre d'images dans les CSV :", len(metadata))

    # Vérifier les colonnes nécessaires
    required_columns = [
        "image_path",
        "patient_id",
        "mayo_label"
    ]

    for column in required_columns:
        if column not in metadata.columns:
            raise ValueError(
                f"Colonne manquante dans les CSV : {column}"
            )

    # Ouvrir le ZIP
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        for index, row in metadata.iterrows():

            image_path = row["image_path"]
            patient_id = row["patient_id"]
            label = int(row["mayo_label"])

            try:

                # Lire les octets de l'image
                image_bytes = archive.read(image_path)

                # Calculer l'empreinte de l'image
                image_hash = hashlib.md5(
                    image_bytes
                ).hexdigest()

                # Rechercher les doublons exacts
                if image_hash in hashes:

                    original = hashes[image_hash]

                    duplicates.append({
                        "original_path": original["image_path"],
                        "original_label": original["label"],
                        "original_patient": original["patient_id"],
                        "duplicate_path": image_path,
                        "duplicate_label": label,
                        "duplicate_patient": patient_id
                    })

                else:

                    hashes[image_hash] = {
                        "image_path": image_path,
                        "label": label,
                        "patient_id": patient_id
                    }

                # Vérifier l'intégrité de l'image
                with Image.open(
                    BytesIO(image_bytes)
                ) as image:

                    image.load()

                    size = image.size
                    image_format = image.format

                    dimensions[size] += 1
                    formats[image_format] += 1

                    classes_dimensions[label][size] += 1

            except Exception as error:

                corrupted.append({
                    "image_path": image_path,
                    "error": str(error)
                })

            # Afficher la progression
            if (index + 1) % 1000 == 0:
                print(
                    f"Images vérifiées : "
                    f"{index + 1}/{len(metadata)}"
                )

    # ==========================================
    # AFFICHAGE DES RESULTATS
    # ==========================================

    print("\n========== RESULTATS ==========")

    print("\n1. DIMENSIONS")

    for size, count in dimensions.most_common():
        print(f"{size} : {count} images")

    print("\n2. FORMATS")

    for image_format, count in formats.most_common():
        print(f"{image_format} : {count} images")

    print("\n3. DIMENSIONS PAR CLASSE")

    for label in sorted(classes_dimensions):

        print(f"\nMayo {label}")

        for size, count in classes_dimensions[label].most_common():
            print(f"{size} : {count} images")

    print("\n4. IMAGES ENDOMMAGEES")

    print("Nombre :", len(corrupted))

    for item in corrupted[:10]:
        print(item["image_path"])
        print("Erreur :", item["error"])

    print("\n5. DOUBLONS EXACTS")

    print("Nombre de répétitions :", len(duplicates))

    for number, item in enumerate(duplicates, start=1):

        print(f"\n--- DOUBLON {number} ---")

        print("Image originale :", item["original_path"])
        print("Label original :", item["original_label"])
        print("Patient original :", item["original_patient"])

        print("Image dupliquée :", item["duplicate_path"])
        print("Label dupliqué :", item["duplicate_label"])
        print("Patient dupliqué :", item["duplicate_patient"])

        if item["original_label"] != item["duplicate_label"]:
            print("ATTENTION : LABELS DIFFERENTS")

        if item["original_patient"] != item["duplicate_patient"]:
            print("ATTENTION : PATIENTS DIFFERENTS")

    print("\n========== FIN DE L'AUDIT ==========")


if __name__ == "__main__":
    main()
