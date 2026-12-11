import torch
import torch.nn as nn
from torchvision import models


def create_model(num_classes=4):
    # Charger DenseNet121 pré-entraîné sur ImageNet
    model = models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    )
    
    # Geler les paramètres du réseau initial
    for param in model.parameters():
        param.requires_grad = False

    # Remplacer la dernière couche par notre classificateur Mayo
    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        num_classes
    )

    return model


if __name__ == "__main__":
    device = torch.device("cpu")

    model = create_model(num_classes=4)
    model = model.to(device)

    # Vérifier le fonctionnement du modèle
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)

    print("DenseNet121 créé avec succès !")
    print("Device :", device)
    print("Dimensions de sortie :", output.shape)
    print("Nombre de classes :", output.shape[1])
