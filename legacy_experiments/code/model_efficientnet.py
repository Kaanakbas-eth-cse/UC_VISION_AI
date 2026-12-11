import torch
import torch.nn as nn
from torchvision import models


def create_efficientnet_model(num_classes=4):

    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.DEFAULT
    )

    # Geler tous les paramètres
    for param in model.parameters():
        param.requires_grad = False

    # Débloquer le dernier bloc convolutif
    for param in model.features[-1].parameters():
        param.requires_grad = True

    # Remplacer le classificateur
    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
        num_classes
    )

    return model
