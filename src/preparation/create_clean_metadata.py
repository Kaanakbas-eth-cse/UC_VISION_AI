from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# Images dont les labels sont contradictoires
duplicates = {
    (143, 6),
    (406, 45),
    (215, 59),
    (280, 1),
    (280, 15),
    (343, 2),
    (343, 8),
    (420, 12),
}

files = {
    "train": PROCESSED_DIR / "train_metadata.csv",
    "validation": PROCESSED_DIR / "validation_metadata.csv",
}

for split, input_path in files.items():

    df = pd.read_csv(input_path)

    # Identifier les lignes correspondant aux images litigieuses
    mask = df.apply(
        lambda row: (
            int(row["patient_id"]),
            int(row["image_number"])
        ) in duplicates,
        axis=1
    )

    removed = df[mask]
    clean_df = df[~mask].copy()

    output_path = PROCESSED_DIR / f"{split}_metadata_clean.csv"
    clean_df.to_csv(output_path, index=False)

    print(f"\n--- {split.upper()} ---")
    print("Images initiales :", len(df))
    print("Lignes exclues :", len(removed))
    print("Images conservées :", len(clean_df))
    print("Fichier créé :", output_path.name)

    if not removed.empty:
        print("\nImages exclues :")
        print(
            removed[
                ["patient_id", "image_number", "mayo_label"]
            ].to_string(index=False)
        )

print("\nNETTOYAGE TERMINE")