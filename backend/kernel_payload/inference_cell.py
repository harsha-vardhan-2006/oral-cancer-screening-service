"""Kaggle inference cell for the oral-cancer DenseNet201 models.

This file is NOT imported by the backend. ``kernel_builder.py`` copies it
verbatim into a generated notebook, right after two cells that define:

    CFG        dict with the model paths, thresholds and preprocessing flags
    IMAGE_B64  the uploaded image as base64 text (no ``data:`` prefix)

It therefore runs on the Kaggle GPU machine and must stay dependency-free
apart from what the Kaggle Python image already ships (torch, torchvision,
Pillow, numpy, opencv).
"""
# ruff: noqa: F821  -- CFG and IMAGE_B64 are injected by the previous cells.

import base64
import glob
import io
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

try:
    import cv2
except Exception:  # pragma: no cover - Kaggle always has opencv
    cv2 = None

RESULT_PATH = CFG.get("result_path", "/kaggle/working/result.json")
IMG_SIZE = int(CFG.get("img_size", 384))
HIDDEN_DIM = int(CFG.get("hidden_dim", 512))
DROPOUT = float(CFG.get("dropout", 0.30))
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def emit(payload):
    """Persist the answer for the backend and echo it into the kernel log."""
    try:
        with open(RESULT_PATH, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except Exception:
        pass
    print("ORAL_RESULT_JSON=" + json.dumps(payload))


# ----------------------------------------------------------------------------
# Preprocessing - identical to the training notebook
# ----------------------------------------------------------------------------
class LetterboxResize:
    """Aspect-ratio preserving resize + padding (deterministic, not aug)."""

    def __init__(self, size=384, fill=(0, 0, 0)):
        self.size = int(size)
        self.fill = fill

    def __call__(self, img):
        img = img.convert("RGB")
        w, h = img.size
        if w <= 0 or h <= 0:
            return Image.new("RGB", (self.size, self.size), self.fill)

        scale = self.size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.BICUBIC)

        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(img, ((self.size - new_w) // 2, (self.size - new_h) // 2))
        return canvas


eval_tfms = transforms.Compose(
    [
        LetterboxResize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


def apply_smartom_clahe(pil_img, unsharp=True):
    """Deterministic SMART-OM preprocessing from training (no augmentation).

    1) gray-world white balance, 2) LAB-channel CLAHE, 3) optional unsharp mask.
    """
    img = np.array(pil_img.convert("RGB")).astype(np.float32)

    channel_means = img.reshape(-1, 3).mean(axis=0)
    gray_mean = channel_means.mean()
    scale = gray_mean / np.maximum(channel_means, 1e-6)
    img = np.clip(img * scale.reshape(1, 1, 3), 0, 255).astype(np.uint8)

    if cv2 is not None:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2RGB)
        if unsharp:
            blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
            img = cv2.addWeighted(img, 1.15, blur, -0.15, 0)
            img = np.clip(img, 0, 255).astype(np.uint8)

    return Image.fromarray(img)


# ----------------------------------------------------------------------------
# Model - copied from the training notebook so the state dict matches
# ----------------------------------------------------------------------------
class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.avg_pool2d(x, (x.size(-2), x.size(-1)))
        return x.pow(1.0 / self.p)


class DenseNet201Classifier(nn.Module):
    """Backbone + GeM + 2-layer adapter head.

    Two checkpoint layouts exist for this architecture and they are otherwise
    identical: the training notebook keeps a ``nn.Flatten()`` as the first head
    module (so the first Linear sits at index 1), while the grouped-split
    training script lets GeM flatten the tensor itself (first Linear at index
    0). ``flatten`` selects which one to build; ``load_model`` detects it from
    the checkpoint keys.
    """

    def __init__(self, num_classes=2, hidden_dim=HIDDEN_DIM, dropout_rate=DROPOUT, flatten=True):
        super().__init__()
        # weights=None: no download, we load the fine-tuned checkpoint instead.
        backbone = models.densenet201(weights=None)
        self.features = backbone.features
        self.pool = GeM()
        self.flatten = flatten
        features = backbone.classifier.in_features
        layers = [nn.Flatten()] if flatten else []
        layers += [
            nn.Linear(features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, num_classes),
        ]
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = F.relu(x, inplace=True)
        x = self.pool(x)
        if not self.flatten:
            x = x.flatten(1)
        return self.head(x)


# ----------------------------------------------------------------------------
# Checkpoint loading
# ----------------------------------------------------------------------------
def find_checkpoint(weights_file):
    """Locate a checkpoint, tolerating whatever nesting Kaggle mounts."""
    if os.path.isfile(weights_file):
        return weights_file
    for pattern in (
        "/kaggle/input/**/" + weights_file,
        "/kaggle/working/**/" + weights_file,
        "/kaggle/temp/**/" + weights_file,
    ):
        hits = sorted(glob.glob(pattern, recursive=True))
        if hits:
            return hits[0]
    return None


def unwrap_state(state):
    """Accept a raw state dict or a {"state_dict"|"model": ...} wrapper."""
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    return state


def uses_flatten_module(state):
    """True for the notebook layout (Flatten first), False when GeM flattens."""
    keys = set(state.keys()) if hasattr(state, "keys") else set()
    if "head.0.weight" in keys:
        return False
    return "head.1.weight" in keys


def load_model(path):
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # older torch without weights_only
        raw = torch.load(path, map_location="cpu")
    state = unwrap_state(raw)

    model = DenseNet201Classifier(flatten=uses_flatten_module(state)).to(DEVICE)

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        expected = set(model.state_dict().keys())
        found = set(state.keys()) if isinstance(state, dict) else set()
        missing = sorted(expected - found)[:8]
        unexpected = sorted(found - expected)[:8]
        raise RuntimeError(
            "Checkpoint does not match DenseNet201Classifier. "
            f"Missing keys: {missing}. Unexpected keys: {unexpected}. "
            f"Original error: {exc}"
        )

    model.eval()
    return model


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------
def predict_one(key, spec, image):
    started = time.time()
    checkpoint = find_checkpoint(spec["weights_file"])
    if checkpoint is None:
        raise FileNotFoundError(
            f"{spec['weights_file']} was not found under /kaggle/input. "
            f"Check that {CFG.get('weights_dataset')} is attached to this kernel."
        )

    prepared = (
        apply_smartom_clahe(image, unsharp=bool(spec.get("unsharp", True)))
        if spec.get("clahe")
        else image
    )
    tensor = eval_tfms(prepared).unsqueeze(0).to(DEVICE)

    model = load_model(checkpoint)
    with torch.inference_mode():
        with torch.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits = model(tensor)
        probs = torch.softmax(logits.float(), dim=1)[0]
    cancer_prob = float(probs[1].item())
    del model, tensor, logits, probs
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    threshold = float(spec.get("threshold", 0.5))
    positive = cancer_prob >= threshold
    return {
        "key": key,
        "display_name": spec.get("display_name", key),
        "dataset": spec.get("dataset", key),
        "positive_label": spec.get("positive_label", "cancer"),
        "negative_label": spec.get("negative_label", "non_cancer"),
        "probability": round(cancer_prob, 6),
        "threshold": threshold,
        "prediction": spec.get("positive_label", "cancer")
        if positive
        else spec.get("negative_label", "non_cancer"),
        "positive": bool(positive),
        "confidence": round(max(cancer_prob, 1.0 - cancer_prob), 6),
        "checkpoint": os.path.basename(checkpoint),
        "latency_ms": int((time.time() - started) * 1000),
    }


def main():
    started = time.time()
    mode = CFG.get("mode", "both")
    specs = CFG["models"]

    if DEVICE.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
    else:
        gpu_name = "cpu (no GPU allocated - results are valid but slower)"

    image = Image.open(io.BytesIO(base64.b64decode(IMAGE_B64))).convert("RGB")

    selected = [key for key in ("histo", "smartom") if mode in ("both", key)]
    results = [predict_one(key, specs[key], image) for key in selected]

    if len(results) == 2:
        combined = {
            "verdict": "review_recommended"
            if any(item["positive"] for item in results)
            else "no_suspicious_findings",
            "max_probability": round(max(item["probability"] for item in results), 6),
            "explanation": (
                "At least one model flagged the image as suspicious."
                if any(item["positive"] for item in results)
                else "Neither model exceeded its decision threshold."
            ),
        }
    else:
        only = results[0]
        combined = {
            "verdict": "review_recommended" if only["positive"] else "no_suspicious_findings",
            "max_probability": only["probability"],
            "explanation": (
                f"{only['display_name']} "
                + ("flagged the image as suspicious." if only["positive"] else "did not flag the image.")
            ),
        }

    emit(
        {
            "ok": True,
            "mode": mode,
            "device": str(DEVICE),
            "gpu": gpu_name,
            "torch": torch.__version__,
            "image_size": IMG_SIZE,
            "results": results,
            "combined": combined,
            "total_ms": int((time.time() - started) * 1000),
        }
    )


try:
    main()
except Exception as exc:  # keep the notebook successful, report the failure
    emit(
        {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            "device": str(DEVICE),
        }
    )
