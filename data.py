"""Read the course image/map pairs; keep category and image ID together."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from transalnet import INPUT_SIZE, PROJECT


cv2.setNumThreads(1)
DATA_ROOT = PROJECT.parent / "DATA"
TRAIN_ROOT = DATA_ROOT / "3-Saliency-TrainSet"
TEST_ROOT = DATA_ROOT / "3-Saliency-TestSet"


@dataclass(frozen=True)
class Pair:
    key: str
    category: str
    image: Path
    target: Path


def _index(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing data directory: {folder}")
    return {
        path.relative_to(folder).as_posix(): path
        for path in folder.glob("*/*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }


def discover(root):
    root = Path(root)
    images = _index(root / "Stimuli")
    targets = _index(root / "FIXATIONMAPS")
    if not images:
        raise ValueError(f"No category/image files under {root / 'Stimuli'}")
    if images.keys() != targets.keys():
        missing = sorted(images.keys() - targets.keys())
        extra = sorted(targets.keys() - images.keys())
        raise ValueError(f"Unpaired files in {root}: missing maps {missing[:5]}, extra maps {extra[:5]}")
    return [Pair(key, key.split("/", 1)[0], images[key], targets[key]) for key in sorted(images)]


def stratified_split(pairs, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("The validation fraction must be between 0 and 1.")
    groups = defaultdict(list)
    for pair in pairs:
        groups[pair.category].append(pair)
    fit, val = [], []
    rng = random.Random(seed)
    for category, group in sorted(groups.items()):
        if len(group) < 2:
            raise ValueError(f"At least two training images are required for category {category}.")
        rng.shuffle(group)
        count = min(len(group) - 1, max(1, round(len(group) * fraction)))
        val.extend(group[:count])
        fit.extend(group[count:])
    return fit, val


def resized(path, size, mode):
    """Return the resized image and the original (width, height). CLI sizes are (height, width)."""
    height, width = size
    with Image.open(path) as image:
        original = image.size
        # JPEG decoder can downsample before materializing the 1920 x 1080 frame.
        image.draft(mode, (width, height))
        small = image.convert(mode).resize((width, height), Image.Resampling.BILINEAR)
    return small, original


def content_box(original, size):
    """Placement of the aspect-preserving resize in the network canvas."""
    width, height = original
    canvas_h, canvas_w = size
    if height * canvas_w > width * canvas_h:
        w, h = max(1, width * canvas_h // height), canvas_h
    else:
        w, h = canvas_w, max(1, height * canvas_w // width)
    left, top = (canvas_w - w) // 2, (canvas_h - h) // 2
    return left, top, left + w, top + h


def read_cv(path, flags):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def prepared_input(path, size=INPUT_SIZE):
    if tuple(size) != INPUT_SIZE:
        raise ValueError(f"TranSalNet_Dense expects input (H, W) = {INPUT_SIZE}")
    # Match the authors' testing.ipynb: OpenCV BGR, pad value 1/255, input in [0, 1].
    image = read_cv(path, cv2.IMREAD_COLOR)
    original = (image.shape[1], image.shape[0])
    left, top, right, bottom = content_box(original, size)
    canvas = np.full((*size, 3), 1, dtype=np.uint8)
    canvas[top:bottom, left:right] = cv2.resize(image, (right - left, bottom - top))
    return TF.to_tensor(canvas), original


class PairedDataset(Dataset):
    def __init__(self, pairs, size=INPUT_SIZE, augment=False):
        self.pairs = pairs
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        image, original = prepared_input(pair.image, self.size)
        gt = read_cv(pair.target, cv2.IMREAD_GRAYSCALE)
        if (gt.shape[1], gt.shape[0]) != original:
            raise ValueError(f"Image/map size mismatch for {pair.key}")
        left, top, right, bottom = content_box(original, self.size)
        target = np.zeros(self.size, dtype=np.uint8)
        target[top:bottom, left:right] = cv2.resize(gt, (right - left, bottom - top))
        if not target.any():
            raise ValueError(f"Empty fixation density for {pair.key}")
        valid = torch.zeros((1, *self.size), dtype=torch.bool)
        valid[:, top:bottom, left:right] = True
        target = TF.to_tensor(target)
        if self.augment and torch.rand(()) < 0.5:
            image, target, valid = image.flip(-1), target.flip(-1), valid.flip(-1)
        return image, target, valid
