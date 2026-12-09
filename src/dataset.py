"""
Lecture des images LIMUC directement depuis le fichier ZIP.

Avantage : pas besoin de décompresser les ~1.6 Go d'images sur le disque.
Chaque ligne du CSV de métadonnées (data/processed/*_metadata_clean.csv)
donne le chemin de l'image dans le ZIP, l'identifiant du patient et le
score de Mayo (0 à 3).
"""

from pathlib import Path
from io import BytesIO
import zipfile

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class LIMUCDataset(Dataset):
    """Dataset PyTorch : renvoie (image transformée, score Mayo)."""

    def __init__(self, metadata_csv, zip_path, transform=None):
        self.metadata = pd.read_csv(metadata_csv)   # colonnes : image_path, patient_id, image_number, mayo_label
        self.zip_path = Path(zip_path)
        self.transform = transform
        # Le ZIP est ouvert plus tard (au 1er accès), dans chaque processus
        # de chargement : un fichier ZIP ouvert ne peut pas être partagé
        # entre plusieurs processus (num_workers > 0).
        self.archive = None

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]

        image_path = row["image_path"]
        label = int(row["mayo_label"])

        if self.zip_path.is_dir():
            # Cas d'un ZIP déjà décompressé (ex. Kaggle décompresse les ZIP
            # envoyés) : zip_path est alors le dossier qui contient
            # "train_and_validation_sets/".
            image_bytes = (self.zip_path / image_path).read_bytes()
        else:
            # Ouvrir le ZIP uniquement lors du premier accès
            if self.archive is None:
                self.archive = zipfile.ZipFile(self.zip_path, "r")
            # Lire l'image directement depuis le ZIP
            image_bytes = self.archive.read(image_path)

        # Conversion en RGB

        with Image.open(BytesIO(image_bytes)) as img:
            image = img.convert("RGB")

        # Augmentations (train) ou simple redimensionnement (validation/test)
        if self.transform is not None:
            image = self.transform(image)

        return image, label
