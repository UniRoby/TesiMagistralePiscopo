"""Local residual refinement; central outputs never depend on tile padding."""
from __future__ import annotations

from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .trufor_evaluation import autocast

HALO = 8
CORE = 16
PATCH = 32


class Refiner3D(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for channels, dilation in ((5, 1), (16, 2), (16, 4)):
            layers.extend((nn.Conv3d(channels, 16, 3, padding=dilation, dilation=dilation), nn.ReLU()))
        self.features = nn.Sequential(*layers)
        self.head = nn.Conv3d(16, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, image_prior, spacing):
        if image_prior.ndim != 5 or image_prior.shape[1] != 2 or spacing.shape != (len(image_prior), 3):
            raise ValueError("Expected B,2,D,H,W CT/prior and B,3 spacing")
        geometry = spacing.to(image_prior.dtype)[:, :, None, None, None].expand(-1, -1, *image_prior.shape[2:])
        correction = self.head(self.features(torch.cat((image_prior, geometry), dim=1))).float()
        prior = image_prior[:, 1:2].float().clamp(1e-6, 1 - 1e-6)
        return torch.logit(prior) + correction


def refinement_loss(logits, target, valid):
    if logits.shape != target.shape or valid.shape != target.shape or not valid.any():
        raise ValueError("Logits, target and nonempty validity mask must have identical shapes")
    target, valid = target.float(), valid.float()
    probability = logits.float().sigmoid()
    pt = torch.where(target.bool(), probability, 1 - probability)
    alpha = torch.where(target.bool(), 0.75, 0.25)
    focal = (alpha * (1 - pt).square() * F.binary_cross_entropy_with_logits(
        logits.float(), target, reduction="none") * valid).sum() / valid.sum()
    dims = tuple(range(1, target.ndim))
    truth = target * valid
    predicted = probability * valid
    dice = 1 - (2 * (predicted * truth).sum(dims) + 1e-6) / (
        predicted.sum(dims) + truth.sum(dims) + 1e-6)
    return focal + (dice * (truth.sum(dims) > 0)).mean()


def crop(array, start, shape, *, edge=False):
    """Crop native coordinates, padding only outside the actual CT."""
    start, shape = tuple(map(int, start)), tuple(map(int, shape))
    before = [max(0, -s) for s in start]
    after = [max(0, s + n - limit) for s, n, limit in zip(start, shape, array.shape)]
    slices = tuple(slice(max(0, s), min(limit, s + n)) for s, n, limit in zip(start, shape, array.shape))
    part = array[slices]
    padding = tuple(zip(before, after))
    result = np.pad(part, padding, mode="edge" if edge else "constant")
    if result.shape != shape:
        raise ValueError("Crop lies outside the volume")
    return result


@torch.inference_mode()
def refine_tiles(model, image, prior, spacing, device, core_shape=(16, 128, 128)):
    if image.shape != prior.shape or image.ndim != 3:
        raise ValueError("Image and prior must share native Z,Y,X shape")
    if len(core_shape) != 3 or any(v < 1 for v in core_shape):
        raise ValueError("Tile core must have three positive dimensions")
    model.eval()
    geometry = torch.tensor([spacing], dtype=torch.float32, device=device)
    for start in product(*(range(0, limit, n) for limit, n in zip(image.shape, core_shape))):
        size = tuple(min(n, limit - s) for s, n, limit in zip(start, core_shape, image.shape))
        outer_start = tuple(s - HALO for s in start)
        outer_size = tuple(n + 2 * HALO for n in size)
        patch = np.stack([crop(a, outer_start, outer_size, edge=True) for a in (image, prior)])
        if not np.isfinite(patch).all() or patch.min() < 0 or patch.max() > 1:
            raise ValueError("Invalid normalized CT/prior")
        with autocast(device):
            logits = model(torch.from_numpy(patch).unsqueeze(0).to(device), geometry)
        center = (0, 0, *(slice(HALO, HALO + n) for n in size))
        probability = logits[center].float().sigmoid().cpu().numpy()
        if not np.isfinite(probability).all():
            raise FloatingPointError("Non-finite refined prediction")
        yield tuple(slice(s, s + n) for s, n in zip(start, size)), probability
