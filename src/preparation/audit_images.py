
from pathlib import Path
from io import BytesIO
import zipfile
import random

import pandas as pd
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_DIR / "data" / "raw" / "LIMUC" / "train_and_validation_sets.zip"
CSV_PATH = PROJECT_DIR / "data" / "processed" / "train_metadata.csv"
OUTPUT_PATH = PROJECT_DIR / "results" / "audit_train_samples.png"

random.seed(42)

metadata = pd.read_csv(CSV_PATH)

cell_width = 240
cell_height = 210
images_per_class = 8

sheet = Image.new(
    "RGB",
    (cell_width * 4, cell_height * images_per_class),
    "white"
)

draw = ImageDraw.Draw(sheet)

with zipfile.ZipFile(ZIP_PATH, "r") as archive:

    for label in range(4):

        class_data = metadata[
            metadata["mayo_label"] == label
        ]

        samples = class_data.sample(
            n=min(images_per_class, len(class_data)),
            random_state=42
        )

        for row_index, (_, row) in enumerate(samples.iterrows()):

            image_path = row["image_path"]

            image_bytes = archive.read(image_path)

            with Image.open(BytesIO(image_bytes)) as original:

                original_size = original.size
                image = original.convert("RGB")
                image.thumbnail((220, 155))

            x = label * cell_width
            y = row_index * cell_height

            image_x = x + (cell_width - image.width) // 2
            image_y = y + 5

            sheet.paste(image, (image_x, image_y))

            patient_id = row["patient_id"]

            draw.text(
                (x + 5, y + 165),
                f"Mayo {label} | Patient {patient_id}",
                fill="black"
            )

            draw.text(
                (x + 5, y + 183),
                f"Original: {original_size}",
                fill="black"
            )

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT_PATH)

print("Audit visuel terminé.")
print("Images examinées :", 4 * images_per_class)
print("Fichier :", OUTPUT_PATH)
