"""Read the MVTec AD folder layout: <category>/{train,test,ground_truth}/<defect>/*.png."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .runtime import IMAGE_SIZE, preprocess, read_rgb


@dataclass(frozen=True)
class Sample:
    path: Path
    defect: str  # "good" for normal parts
    mask_path: Path | None = None

    @property
    def label(self) -> int:
        return int(self.defect != "good")

    def tensor(self, size: int = IMAGE_SIZE) -> np.ndarray:
        return preprocess(read_rgb(self.path), size)

    def mask(self, size: int = IMAGE_SIZE) -> np.ndarray:
        if self.mask_path is None:
            return np.zeros((size, size), bool)
        mask = cv2.imread(str(self.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"cannot read mask: {self.mask_path}")
        return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST) > 0


def train_samples(category_dir) -> list[Sample]:
    paths = sorted((Path(category_dir) / "train" / "good").glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no training images under {category_dir}/train/good")
    return [Sample(p, "good") for p in paths]


def test_samples(category_dir) -> list[Sample]:
    root = Path(category_dir)
    samples = []
    for path in sorted((root / "test").glob("*/*.png")):
        defect = path.parent.name
        mask = None
        if defect != "good":
            mask = root / "ground_truth" / defect / f"{path.stem}_mask.png"
            if not mask.exists():
                raise FileNotFoundError(mask)
        samples.append(Sample(path, defect, mask))
    if not samples:
        raise FileNotFoundError(f"no test images under {root}/test")
    return samples


def split_calibration(samples, fraction=0.15, minimum=10, seed=0):
    """Hold out some good images to set the threshold, so it never sees the test set."""
    count = min(max(minimum, round(len(samples) * fraction)), len(samples) // 2)
    order = np.random.default_rng(seed).permutation(len(samples))
    held = set(order[:count].tolist())
    fit = [s for i, s in enumerate(samples) if i not in held]
    return fit, [s for i, s in enumerate(samples) if i in held]
