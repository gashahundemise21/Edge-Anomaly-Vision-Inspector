"""Run an exported inspector. Needs only NumPy, OpenCV and ONNX Runtime (no PyTorch)."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMAGE_SIZE = 256


def read_rgb(path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """HxWx3 uint8 RGB -> 3xSxS float32 in [0, 1]. Shared by training and inference.

    The whole image is resized, never cropped, so defects near the border stay visible.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"expected HxWx3 uint8 RGB, got {rgb.shape} {rgb.dtype}")
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return resized.transpose(2, 0, 1).astype(np.float32) / 255.0


@dataclass
class Result:
    score: float
    threshold: float
    heatmap: np.ndarray  # float32 anomaly score per pixel, at the input image's size

    @property
    def is_defective(self) -> bool:
        return self.score > self.threshold


class Inspector:
    """Loads an ONNX file that already contains the backbone, memory bank and threshold."""

    def __init__(self, path, providers=("CPUExecutionProvider",), threads: int = 0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(Path(path)), options, providers=list(providers))
        meta = self.session.get_modelmeta().custom_metadata_map
        self.threshold = float(meta["threshold"])
        self.category = meta.get("category", "")
        self.size = int(meta.get("image_size", IMAGE_SIZE))

    def run_batch(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """1x3xSxS tensor -> (scores [1], maps [1, S, S])."""
        return tuple(self.session.run(["score", "map"], {"image": tensor}))

    def __call__(self, rgb: np.ndarray) -> Result:
        scores, maps = self.run_batch(preprocess(rgb, self.size)[None])
        height, width = rgb.shape[:2]
        heatmap = cv2.resize(maps[0], (width, height), interpolation=cv2.INTER_LINEAR)
        return Result(float(scores[0]), self.threshold, heatmap)


def overlay(rgb: np.ndarray, heatmap: np.ndarray, threshold: float, alpha=0.5) -> np.ndarray:
    """Blend the heatmap over the image and outline pixels above the threshold.

    The colour scale is tied to the threshold, not to each image's own range. A good part
    therefore stays blue instead of having its noise stretched to red.
    """
    scaled = np.clip((heatmap / threshold - 0.5) / 1.0, 0, 1)
    colour = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
    out = cv2.addWeighted(rgb, 1 - alpha, colour, alpha, 0)
    mask = (heatmap > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(out, contours, -1, (255, 255, 255), max(2, rgb.shape[0] // 200))
