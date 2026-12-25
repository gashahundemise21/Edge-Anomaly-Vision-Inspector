"""Image AUROC, pixel AUROC and PRO, the three standard MVTec AD metrics."""

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score


def pro_score(masks: np.ndarray, maps: np.ndarray, max_fpr: float = 0.3, steps: int = 2000):
    """Area under the per-region-overlap curve up to `max_fpr`, scaled to 0..1.

    Pixel AUROC is dominated by large defects. PRO gives every connected defect region the
    same weight, so missing a small scratch costs as much as missing a big stain.
    """
    masks = masks.astype(bool)
    normal = np.sort(maps[~masks])
    # Thresholds at evenly spaced false-positive rates; no approximation of the FPR axis.
    fpr = np.linspace(0, max_fpr, steps)
    index = np.clip(np.ceil(len(normal) * (1 - fpr)).astype(int) - 1, 0, len(normal) - 1)
    thresholds = normal[index]
    overlaps = []
    for mask, scores in zip(masks, maps, strict=True):
        regions, count = label(mask, structure=np.ones((3, 3)))
        for region in range(1, count + 1):
            values = np.sort(scores[regions == region])
            overlaps.append(1 - np.searchsorted(values, thresholds, side="right") / len(values))
    if not overlaps:
        raise ValueError("PRO needs at least one defect region")
    return float(np.trapezoid(np.mean(overlaps, 0), fpr) / max_fpr)


def evaluate(labels, scores, masks, maps, threshold) -> dict:
    labels = np.asarray(labels).astype(bool)
    flagged = np.asarray(scores) > threshold
    return {
        "image_auroc": float(roc_auc_score(labels, scores)),
        "pixel_auroc": float(roc_auc_score(masks.ravel(), maps.ravel())),
        "pro": pro_score(masks, maps),
        "recall": float(flagged[labels].mean()),
        "false_alarm_rate": float(flagged[~labels].mean()),
        "defective": int(labels.sum()),
        "good": int((~labels).sum()),
    }
