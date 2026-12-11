"""
Reads LIMUC images directly from the ZIP archive.

No need to extract the ~1.6 GB of images to disk. Each row of the metadata
CSV (data/processed/*_metadata_clean.csv) gives the image path inside the
ZIP, the patient ID and the Mayo score (0 to 3).
"""

from pathlib import Path
from io import BytesIO
import zipfile

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class LIMUCDataset(Dataset):
    """PyTorch dataset returning (transformed image, Mayo score)."""

    def __init__(self, metadata_csv, zip_path, transform=None):
        self.metadata = pd.read_csv(metadata_csv)   # columns: image_path, patient_id, image_number, mayo_label
        self.zip_path = Path(zip_path)
        self.transform = transform
        # The ZIP is opened lazily (on first access) in each loader process:
        # an open ZIP file cannot be shared between processes (num_workers > 0).
        self.archive = None

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]

        image_path = row["image_path"]
        label = int(row["mayo_label"])

        if self.zip_path.is_dir():
            # Already extracted ZIP (e.g. Kaggle extracts uploaded ZIPs):
            # zip_path is then the folder that contains "train_and_validation_sets/".
            image_bytes = (self.zip_path / image_path).read_bytes()
        else:
            # Open the ZIP on first access only
            if self.archive is None:
                self.archive = zipfile.ZipFile(self.zip_path, "r")
            # Read the image directly from the ZIP
            image_bytes = self.archive.read(image_path)

        with Image.open(BytesIO(image_bytes)) as img:
            image = img.convert("RGB")

        # Augmentation (train) or plain resizing (validation/test)
        if self.transform is not None:
            image = self.transform(image)

        return image, label
