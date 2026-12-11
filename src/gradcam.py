"""
Single-image prediction and Grad-CAM activation maps.

Used by the web app (app/app.py) and from the command line:
    python gradcam.py image.bmp [image2.png ...]
which prints the Mayo score and writes image_gradcam.png next to each image.

Prediction: ensemble of the models found in models/ (mean of the TTA
probabilities and mean of the validation-tuned thresholds), exactly as in
evaluate_ordinal.py.

Activation map: Grad-CAM computed on the expected grade
    E[y] = 0*p0 + 1*p1 + 2*p2 + 3*p3
i.e. the regions that push the predicted severity up. This shows what
influenced the model; it is not a lesion segmentation.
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

# Reference ensemble: macro-F1 0.761 / QWK 0.880 on the LIMUC test set
DEFAULT_MODELS = [
    "ordinal_best_model.pth", "ordinal_seed1_best_model.pth", "ordinal_seed2_best_model.pth",
    "convnext_reg_best_model.pth", "convnext_reg_s1_best_model.pth", "convnext_reg_s2_best_model.pth",
]


class MayoPredictor:
    """Loads one or more checkpoints and predicts one image at a time."""

    def __init__(self, names=None, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        names = names or [n for n in DEFAULT_MODELS if (MODEL_DIR / n).exists()]
        if not names:
            raise FileNotFoundError(f"No .pth checkpoint found in {MODEL_DIR}")
        self.names, self.models, self.transforms, thresholds = [], [], [], []
        for name in names:
            # weights_only=False: our own checkpoints also store numpy metrics
            ckpt = torch.load(MODEL_DIR / name, map_location=self.device, weights_only=False)
            model = create_model(ckpt.get("backbone", "densenet121"), pretrained=False).to(self.device).eval()
            model.load_state_dict(ckpt["model_state_dict"])
            for p in model.parameters():          # weight gradients are not needed
                p.requires_grad_(False)
            self.names.append(name)
            self.models.append(model)
            self.transforms.append(make_val_transforms(tuple(ckpt.get("image_size", IMAGE_SIZE))))
            thresholds.append(ckpt["thresholds"])
        self.thresholds = np.mean(thresholds, axis=0)

    def _one_model(self, model, x):
        """TTA probabilities and Grad-CAM of one model for one image x of shape (1, 3, H, W)."""
        store = {}

        def hook(module, inputs, output):
            # Keep the activations of the last convolutional block ("features") and
            # their gradient. Return a COPY: DenseNet then applies an in-place ReLU
            # that would otherwise overwrite the stored tensor.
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
        weights = grad.mean(dim=(1, 2))                        # channel importance
        cam = F.relu((weights[:, None, None] * act).sum(0))    # regions that increase E[y]
        cam = cam / (cam.max() + 1e-8)

        with torch.no_grad():                                  # same TTA as the evaluation
            probs = (probs + F.softmax(model(torch.flip(x, dims=[3])), dim=1)
                     + F.softmax(model(torch.flip(x, dims=[2])), dim=1)) / 3
        return probs[0].detach().cpu().numpy(), cam.detach().cpu().numpy()

    def predict(self, image):
        """image: PIL.Image. Returns probabilities, scores and the activation map."""
        image = image.convert("RGB")
        w, h = image.size
        all_probs, cams = [], []
        for model, tf in zip(self.models, self.transforms):
            x = tf(image).unsqueeze(0).to(self.device)
            probs, cam = self._one_model(model, x)
            all_probs.append(probs)
            # Resize each map to the original image before averaging
            cam = F.interpolate(torch.from_numpy(cam)[None, None], size=(h, w),
                                mode="bilinear", align_corners=False)[0, 0].numpy()
            cams.append(cam)
        probs = np.mean(all_probs, axis=0)
        cam = np.mean(cams, axis=0)
        cam = cam / (cam.max() + 1e-8)
        expected = float(probs @ np.arange(NUM_CLASSES))
        return {
            "probs": probs,                                    # P(Mayo 0..3)
            "expected": expected,                              # continuous score, 0..3
            "mayo": int(apply_thresholds(probs[None], self.thresholds)[0]),  # thresholded decision
            "mayo_argmax": int(probs.argmax()),
            "cam": cam,                                        # (h, w), in [0, 1]
        }


def overlay_red(image, cam, expected, max_alpha=0.65):
    """Blend the activation map onto the image in red.

    Opacity follows the map AND the estimated severity: an image predicted as
    normal (E[y] close to 0) stays almost uncoloured, even though the
    normalised map always peaks at 1.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    severity = min(1.0, expected / 1.5)
    # No colour on the black frame and masks of the endoscope video
    tissue = np.clip((rgb.mean(axis=2) - 15) / 25, 0, 1)
    alpha = (max_alpha * severity * cam ** 1.5 * tissue)[..., None]   # power: keep strong regions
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
    print("Models:", ", ".join(predictor.names))
    for path in paths:
        image = Image.open(path)
        r = predictor.predict(image)
        print(f"{path.name}: Mayo {r['mayo']}  (estimate {r['expected']:.2f}/3, "
              f"probabilities {[round(float(p), 3) for p in r['probs']]})")
        out = path.with_name(path.stem + "_gradcam.png")
        overlay_red(image, r["cam"], r["expected"]).save(out)
        print("  map:", out)


if __name__ == "__main__":
    main()
