from pathlib import Path
import zipfile
import re


PROJECT_DIR = Path(__file__).resolve().parents[2]

ZIP_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "LIMUC"
    / "patient_based_classified_images.zip"
)

# Images présentant des labels contradictoires
TARGET_IMAGES = {
    (143, 6),
    (406, 45),
    (215, 59),
    (280, 1),
    (280, 15),
    (343, 2),
    (343, 8),
    (420, 12),
}

if not ZIP_PATH.exists():
    print("ERREUR : archive ZIP introuvable.")
    print(ZIP_PATH)
    raise SystemExit

print("Archive trouvée :", ZIP_PATH.name)

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    matching_files = []

    for filename in archive.namelist():

        match = re.search(
            r"UC_patient_(\d+)_(\d+)\.bmp$",
            filename,
            re.IGNORECASE
        )

        if match is None:
            continue

        patient_id = int(match.group(1))
        image_number = int(match.group(2))

        if (patient_id, image_number) in TARGET_IMAGES:

            mayo_match = re.search(
                r"Mayo\s*([0-3])",
                filename,
                re.IGNORECASE
            )

            mayo_label = (
                mayo_match.group(1)
                if mayo_match
                else "Non identifiable"
            )

            matching_files.append(
                (patient_id, image_number, mayo_label, filename)
            )

    print("\n--- RESULTATS ---")

    if not matching_files:
        print("Aucune des images recherchées n'a été trouvée.")

    else:
        for patient_id, image_number, mayo_label, filename in sorted(matching_files):
            print(
                f"Patient {patient_id} | "
                f"Image {image_number} | "
                f"Mayo {mayo_label}"
            )
            print("  ", filename)

    print("\n--- BILAN PAR IMAGE ---")

    for patient_id, image_number in sorted(TARGET_IMAGES):

        results = [
            item for item in matching_files
            if item[0] == patient_id and item[1] == image_number
        ]

        labels = sorted(set(item[2] for item in results))

        print(
            f"Patient {patient_id}, image {image_number} : "
            f"{len(results)} fichier(s), "
            f"label(s) trouvé(s) : {labels if labels else 'aucun'}"
        )