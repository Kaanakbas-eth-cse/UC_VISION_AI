from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import LIMUCDataset


PROJECT_DIR = Path(__file__).resolve().parents[2]

ZIP_PATH = (
    PROJECT_DIR
    / "data"
    / "raw"
    / "LIMUC"
    / "train_and_validation_sets.zip"
)

TRAIN_CSV = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "train_metadata_clean.csv"
)

VAL_CSV = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "validation_metadata_clean.csv"
)


image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


train_dataset = LIMUCDataset(
    metadata_csv=TRAIN_CSV,
    zip_path=ZIP_PATH,
    transform=image_transforms
)

val_dataset = LIMUCDataset(
    metadata_csv=VAL_CSV,
    zip_path=ZIP_PATH,
    transform=image_transforms
)


train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)


if __name__ == "__main__":

    images, labels = next(iter(train_loader))

    print("DataLoaders nettoyés créés avec succès !")
    print("Nombre d'images Train :", len(train_dataset))
    print("Nombre d'images Validation :", len(val_dataset))
    print("Dimensions du batch :", images.shape)
    print("Dimensions des labels :", labels.shape)
    print("Labels présents :", torch.unique(labels).tolist())
