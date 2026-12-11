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
# DATASET AUDIT
# ==========================================

def main():

    # Load the train and validation metadata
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

    print("========== DATASET AUDIT ==========")
    print("Images listed in the CSVs:", len(metadata))

    # Check the required columns
    required_columns = [
        "image_path",
        "patient_id",
        "mayo_label"
    ]

    for column in required_columns:
        if column not in metadata.columns:
            raise ValueError(
                f"Missing column in the CSVs: {column}"
            )

    # Open the ZIP
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        for index, row in metadata.iterrows():

            image_path = row["image_path"]
            patient_id = row["patient_id"]
            label = int(row["mayo_label"])

            try:

                # Read the image bytes
                image_bytes = archive.read(image_path)

                # Hash the image
                image_hash = hashlib.md5(
                    image_bytes
                ).hexdigest()

                # Look for exact duplicates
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

                # Check that the image decodes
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

            # Show progress
            if (index + 1) % 1000 == 0:
                print(
                    f"Images checked: "
                    f"{index + 1}/{len(metadata)}"
                )

    # ==========================================
    # RESULTS
    # ==========================================

    print("\n========== RESULTS ==========")

    print("\n1. DIMENSIONS")

    for size, count in dimensions.most_common():
        print(f"{size}: {count} images")

    print("\n2. FORMATS")

    for image_format, count in formats.most_common():
        print(f"{image_format}: {count} images")

    print("\n3. DIMENSIONS PER CLASS")

    for label in sorted(classes_dimensions):

        print(f"\nMayo {label}")

        for size, count in classes_dimensions[label].most_common():
            print(f"{size}: {count} images")

    print("\n4. CORRUPTED IMAGES")

    print("Count:", len(corrupted))

    for item in corrupted[:10]:
        print(item["image_path"])
        print("Error:", item["error"])

    print("\n5. EXACT DUPLICATES")

    print("Duplicates:", len(duplicates))

    for number, item in enumerate(duplicates, start=1):

        print(f"\n--- DUPLICATE {number} ---")

        print("Original image:", item["original_path"])
        print("Original label:", item["original_label"])
        print("Original patient:", item["original_patient"])

        print("Duplicate image:", item["duplicate_path"])
        print("Duplicate label:", item["duplicate_label"])
        print("Duplicate patient:", item["duplicate_patient"])

        if item["original_label"] != item["duplicate_label"]:
            print("WARNING: DIFFERENT LABELS")

        if item["original_patient"] != item["duplicate_patient"]:
            print("WARNING: DIFFERENT PATIENTS")

    print("\n========== END OF AUDIT ==========")


if __name__ == "__main__":
    main()
