from pathlib import Path
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

# Images with contradictory labels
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

    # Find the rows of the disputed images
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
    print("Initial images:", len(df))
    print("Rows removed:", len(removed))
    print("Images kept:", len(clean_df))
    print("File written:", output_path.name)

    if not removed.empty:
        print("\nRemoved images:")
        print(
            removed[
                ["patient_id", "image_number", "mayo_label"]
            ].to_string(index=False)
        )

print("\nCLEANING DONE")