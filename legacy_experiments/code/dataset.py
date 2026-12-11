from pathlib import Path
from io import BytesIO
import zipfile

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class LIMUCDataset(Dataset):
    def __init__(self, metadata_csv, zip_path, transform=None):
        self.metadata = pd.read_csv(metadata_csv)
        self.zip_path = Path(zip_path)
        self.transform = transform
        self.archive = None

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]

        # Ouvrir le ZIP uniquement lors du premier accès
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.zip_path, "r")

        image_path = row["image_path"]
        label = int(row["mayo_label"])

        # Lire l'image directement depuis le ZIP
        image_bytes = self.archive.read(image_path)

        with Image.open(BytesIO(image_bytes)) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label
