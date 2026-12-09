
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]

TRAIN_CSV = PROJECT_DIR / "data" / "processed" / "train_metadata.csv"
VAL_CSV = PROJECT_DIR / "data" / "processed" / "validation_metadata.csv"

PATIENTS_TO_CHECK = [143, 406, 215, 280, 343, 420]


def main():

    train = pd.read_csv(TRAIN_CSV)
    val = pd.read_csv(VAL_CSV)

    train["split"] = "Train"
    val["split"] = "Validation"

    metadata = pd.concat(
        [train, val],
        ignore_index=True
    )

    print("========== AUDIT DES PATIENTS ==========")

    for patient_id in PATIENTS_TO_CHECK:

        patient_data = metadata[
            metadata["patient_id"] == patient_id
        ].copy()

        print(f"\n\n========== PATIENT {patient_id} ==========")

        if patient_data.empty:
            print("Patient introuvable.")
            continue

        print("Split :", patient_data["split"].unique().tolist())
        print("Nombre total d'images :", len(patient_data))

        print("\nRépartition des labels :")

        counts = patient_data["mayo_label"].value_counts().sort_index()

        for label, count in counts.items():
            print(f"Mayo {label} : {count} images")

        print("\nListe des images :")

        patient_data = patient_data.sort_values("image_path")

        for _, row in patient_data.iterrows():

            print(
                f"Image : {row['image_path']} "
                f"| Mayo : {row['mayo_label']} "
                f"| Split : {row['split']}"
            )

    print("\n\n========== FIN DE L'AUDIT ==========")


if __name__ == "__main__":
    main()
