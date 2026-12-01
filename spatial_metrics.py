"""Structure and spatial transport metrics for grayscale fixation density maps."""

from functools import lru_cache

import cv2
import numpy as np
import ot
from scipy.spatial.distance import cdist
from skimage.metrics import structural_similarity


EMD_LONG_SIDE = 32


@lru_cache(maxsize=8)
def transport_grid(height, width):
    factor = min(1.0, EMD_LONG_SIDE / max(width, height))
    gw, gh = max(1, round(width * factor)), max(1, round(height * factor))
    yy, xx = np.indices((gh, gw), dtype=np.float64)
    points = np.column_stack(((xx.ravel() + 0.5) * width / gw, (yy.ravel() + 0.5) * height / gh))
    points /= np.hypot(width, height)
    return (gw, gh), cdist(points, points, metric="euclidean")


def emd_score(gt, pred):
    """Balanced 2-D Wasserstein-1 distance, in fractions of the original image diagonal."""
    grid, cost = transport_grid(*gt.shape)
    distributions = []
    for array in (gt, pred):
        small = cv2.resize(array.astype(np.float32), grid, interpolation=cv2.INTER_AREA)
        masses = small.ravel().astype(np.float64)
        total = masses.sum()
        if total <= 0:
            raise ValueError("EMD requires positive total mass for both maps.")
        distributions.append(masses / total)
    distance, log = ot.emd2(*distributions, cost, numItermax=1_000_000, numThreads=1, log=True)
    if log["warning"] is not None:
        raise RuntimeError(f"EMD solver: {log['warning']}")
    return float(distance)


def ssim_score(gt, pred):
    """Single-scale SSIM of peak-normalized native maps, using Wang et al.'s Gaussian window."""
    x = gt.astype(np.float32) / max(float(gt.max()), 1e-12)
    y = pred.astype(np.float32) / max(float(pred.max()), 1e-12)
    edge = min(11, *x.shape)
    window = edge if edge % 2 else edge - 1
    sigma = min(1.5, (window - 1) / 7) if window < 11 else 1.5
    return float(structural_similarity(x, y, data_range=1.0, win_size=window,
                                       gaussian_weights=window > 1, sigma=sigma, use_sample_covariance=False))
