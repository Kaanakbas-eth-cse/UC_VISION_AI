import torch
import torch.nn as nn
from torchvision import models


def create_finetune_model(num_classes=4):
    # Charger DenseNet121 pré-entraîné sur ImageNet
    model = models.densenet121(
        weights=models.DenseNet121_Weights.DEFAULT
    )

    # Geler tous les paramètres du réseau
    for param in model.parameters():
        param.requires_grad = False

    # Débloquer uniquement le dernier bloc convolutionnel
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True

    # Débloquer la normalisation finale
    for param in model.features.norm5.parameters():
        param.requires_grad = True

    # Remplacer le classificateur par notre classificateur Mayo
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)

    return model


if __name__ == "__main__":
    device = torch.device("cpu")

    model = create_finetune_model(num_classes=4)
    model = model.to(device)

    # Compter les paramètres entraînables
    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    frozen = sum(
        p.numel() for p in model.parameters()
        if not p.requires_grad
    )

    print("Modèle DenseNet121 Fine-tuning créé !")
    print("Device :", device)
    print("Paramètres entraînables :", trainable)
    print("Paramètres gelés :", frozen)
    print("Total :", trainable + frozen)
