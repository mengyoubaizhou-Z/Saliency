"""Shared density conversion, training objective, and course checkpoint loading."""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from data import content_box
from transalnet import ARCHITECTURE, INPUT_SIZE, TranSalNet


def log_density(model, images):
    return model(images).float().clamp_min(1e-12).log()


def training_scores(logits, targets, valid=None):
    """Per-image KL(gt || prediction) and Pearson correlation in float32."""
    scores = logits.float().flatten(1)
    p = targets.float().flatten(1)
    if valid is not None:
        valid = valid.flatten(1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        p = p * valid
    log_q = F.log_softmax(scores, dim=1)
    p = p / p.sum(dim=1, keepdim=True)
    kl = F.kl_div(log_q, p, reduction="none").sum(dim=1)
    # Scale densities to unit mean before centering to keep small dot products well conditioned.
    pixels = p.shape[1] if valid is None else valid.sum(dim=1, keepdim=True)
    center = 1 if valid is None else valid.float()
    cc = F.cosine_similarity(p * pixels - center, log_q.exp() * pixels - center, dim=1, eps=1e-8)
    return kl, cc


def display_density(logits):
    """Peak-normalized density; subtracting the maximum keeps the exponential stable."""
    logits = logits.float()
    return (logits - logits.amax(dim=(-1, -2), keepdim=True)).exp()


def native_map(density, original_size):
    """Encode the prediction as a 16-bit map at the original (width, height)."""
    left, top, right, bottom = content_box(original_size, density.shape)
    density = density[top:bottom, left:right]
    values = np.asarray(Image.fromarray(density).resize(original_size, Image.Resampling.BILINEAR))
    return np.rint(values * (65535.0 / max(float(values.max()), 1e-12))).clip(0, 65535).astype(np.uint16)


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        torch.cuda.set_device(0 if device.index is None else device.index)
    return device


def load_model(checkpoint, device):
    if torch.device(device).type == "cuda":
        # Keep single-image and batched evaluation stable across cuDNN convolution kernels.
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" in payload:
        weights = payload.pop("model")
        state = payload
        if state.get("architecture") != ARCHITECTURE or tuple(state.get("size", ())) != INPUT_SIZE:
            raise ValueError("Expected a course checkpoint for TranSalNet_Dense at 288 × 384.")
    else:
        weights = payload
        state = {"architecture": ARCHITECTURE, "size": list(INPUT_SIZE), "epoch": None}
    model = TranSalNet()
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), state
