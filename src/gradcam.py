"""
=====================================================================
UC-VISION AI - PREDICTION D'UNE IMAGE + CARTE DE CHALEUR (GRAD-CAM)
=====================================================================

Utilisé par l'application (app/app.py), mais aussi en ligne de commande :
  python gradcam.py image.bmp [image2.png ...]
  -> affiche le score Mayo et écrit image_gradcam.png à côté de chaque image.

Prédiction : ensemble des modèles disponibles dans models/ (moyenne des
probabilités avec TTA, moyenne des seuils réglés en validation), exactement
comme evaluate_ordinal.py.

Carte de chaleur : Grad-CAM calculé sur le score attendu
    E[y] = 0*p0 + 1*p1 + 2*p2 + 3*p3
On regarde quelles zones de l'image font MONTER ce score, donc les zones
que le modèle juge les plus inflammatoires. Ce n'est PAS une segmentation
des lésions : c'est ce qui a influencé la décision du modèle.
"""

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from train_ordinal import (
    create_model, make_val_transforms, apply_thresholds,
    MODEL_DIR, NUM_CLASSES, IMAGE_SIZE,
)

# Ensemble de référence : macro-F1 0.761 / QWK 0.880 sur le test LIMUC
DEFAULT_MODELS = [
    "ordinal_best_model.pth", "ordinal_seed1_best_model.pth", "ordinal_seed2_best_model.pth",
    "convnext_reg_best_model.pth", "convnext_reg_s1_best_model.pth", "convnext_reg_s2_best_model.pth",
]


class MayoPredictor:
    """Charge un ou plusieurs modèles et prédit image par image."""

    def __init__(self, names=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        names = names or [n for n in DEFAULT_MODELS if (MODEL_DIR / n).exists()]
        if not names:
            raise FileNotFoundError(f"Aucun modèle .pth trouvé dans {MODEL_DIR}")
        self.names, self.models, self.transforms, thresholds = [], [], [], []
        for name in names:
            # weights_only=False : nos propres checkpoints (cf. evaluate_ordinal.py)
            ckpt = torch.load(MODEL_DIR / name, map_location=self.device, weights_only=False)
            model = create_model(ckpt.get("backbone", "densenet121")).to(self.device).eval()
            model.load_state_dict(ckpt["model_state_dict"])
            for p in model.parameters():          # pas besoin des gradients des poids
                p.requires_grad_(False)
            self.names.append(name)
            self.models.append(model)
            self.transforms.append(make_val_transforms(tuple(ckpt.get("image_size", IMAGE_SIZE))))
            thresholds.append(ckpt["thresholds"])
        self.thresholds = np.mean(thresholds, axis=0)

    def _one_model(self, model, x):
        """Probabilités (avec TTA) + Grad-CAM d'un modèle, pour 1 image x (1,3,H,W)."""
        store = {}

        def hook(module, inputs, output):
            # On garde les activations de la dernière couche convolutive ("features")
            # et leur gradient. On renvoie une COPIE : DenseNet applique ensuite un
            # ReLU "inplace" qui modifierait sinon le tenseur mémorisé.
            store["act"] = output
            output.register_hook(lambda g: store.__setitem__("grad", g))
            return output.clone()

        handle = model.features.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                x = x.clone().requires_grad_(True)
                probs = F.softmax(model(x), dim=1)
                expected = probs[0] @ torch.arange(NUM_CLASSES, dtype=probs.dtype, device=probs.device)
                expected.backward()
        finally:
            handle.remove()

        act, grad = store["act"][0], store["grad"][0]          # (C, h, w)
        weights = grad.mean(dim=(1, 2))                        # importance de chaque canal
        cam = F.relu((weights[:, None, None] * act).sum(0))    # zones qui augmentent E[y]
        cam = cam / (cam.max() + 1e-8)

        with torch.no_grad():                                  # TTA comme à l'évaluation
            probs = (probs + F.softmax(model(torch.flip(x, dims=[3])), dim=1)
                     + F.softmax(model(torch.flip(x, dims=[2])), dim=1)) / 3
        return probs[0].detach().cpu().numpy(), cam.detach().cpu().numpy()

    def predict(self, image):
        """image : PIL.Image. Renvoie un dict avec probabilités, scores et carte."""
        image = image.convert("RGB")
        w, h = image.size
        all_probs, cams = [], []
        for model, tf in zip(self.models, self.transforms):
            x = tf(image).unsqueeze(0).to(self.device)
            probs, cam = self._one_model(model, x)
            all_probs.append(probs)
            # Chaque carte est remise à la taille de l'image d'origine avant la moyenne
            cam = F.interpolate(torch.from_numpy(cam)[None, None], size=(h, w),
                                mode="bilinear", align_corners=False)[0, 0].numpy()
            cams.append(cam)
        probs = np.mean(all_probs, axis=0)
        cam = np.mean(cams, axis=0)
        cam = cam / (cam.max() + 1e-8)
        expected = float(probs @ np.arange(NUM_CLASSES))
        return {
            "probs": probs,                                    # p(Mayo 0..3)
            "expected": expected,                              # score continu 0..3
            "mayo": int(apply_thresholds(probs[None], self.thresholds)[0]),  # décision (seuils)
            "mayo_argmax": int(probs.argmax()),
            "cam": cam,                                        # (h, w) dans [0, 1]
        }


def overlay_red(image, cam, expected, max_alpha=0.65):
    """Superpose la carte en ROUGE sur l'image.

    L'opacité suit la carte ET la sévérité estimée : une image jugée saine
    (E[y] proche de 0) reste presque sans rouge, même si la carte normalisée
    a toujours un maximum à 1.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    severity = min(1.0, expected / 1.5)
    # Pas de rouge sur le cadre et les caches noirs de l'endoscope
    tissue = np.clip((rgb.mean(axis=2) - 15) / 25, 0, 1)
    alpha = (max_alpha * severity * cam ** 1.5 * tissue)[..., None]   # puissance : garde les zones fortes
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    out = (1 - alpha) * rgb + alpha * red
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print(__doc__)
        return
    predictor = MayoPredictor()
    print("Modèles :", ", ".join(predictor.names))
    for path in paths:
        image = Image.open(path)
        r = predictor.predict(image)
        print(f"{path.name}: Mayo {r['mayo']}  (estimation {r['expected']:.2f}/3, "
              f"probas {[round(float(p), 3) for p in r['probs']]})")
        out = path.with_name(path.stem + "_gradcam.png")
        overlay_red(image, r["cam"], r["expected"]).save(out)
        print("  carte :", out)


if __name__ == "__main__":
    main()
