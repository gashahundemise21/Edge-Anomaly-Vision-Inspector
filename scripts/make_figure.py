"""Draw docs/examples.png: photo, true defect mask and predicted heatmap per category.

To avoid cherry-picking, each row uses the test image with the median score among the
category's defective parts.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt

from edge_inspector.data import test_samples
from edge_inspector.runtime import Inspector, overlay, read_rgb

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("categories", nargs="+")
parser.add_argument("--data", type=Path, default=Path("data/mvtec"))
parser.add_argument("--models", type=Path, default=Path("models/resnet18"))
parser.add_argument("--output", type=Path, default=Path("docs/examples.png"))
args = parser.parse_args()

columns = len(args.categories)
figure, axes = plt.subplots(3, columns, figsize=(2.4 * columns, 7.4), squeeze=False)
for column, category in enumerate(args.categories):
    inspector = Inspector(args.models / f"{category}.int8.onnx")
    ranked = []
    for sample in test_samples(args.data / category):
        if sample.label:
            rgb = read_rgb(sample.path)
            ranked.append((inspector(rgb), sample, rgb))
    ranked.sort(key=lambda item: item[0].score)
    result, sample, rgb = ranked[len(ranked) // 2]
    heatmap = overlay(rgb, result.heatmap, result.threshold)
    for row, image in enumerate((rgb, sample.mask(rgb.shape[0]), heatmap)):
        small = cv2.resize(image.astype("uint8"), (400, 400), interpolation=cv2.INTER_AREA)
        axes[row, column].imshow(small, cmap="gray")
        axes[row, column].set(xticks=[], yticks=[])
    verdict = "flagged" if result.is_defective else "missed"
    axes[0, column].set_title(f"{category}\n{sample.defect.replace('_', ' ')}", fontsize=10)
    axes[2, column].set_xlabel(f"{verdict}: {result.score:.1f} / {result.threshold:.1f}")
for row, name in enumerate(("Photo", "True defect", "Model")):
    axes[row, 0].set_ylabel(name, fontsize=11)
figure.tight_layout()
args.output.parent.mkdir(exist_ok=True)
figure.savefig(args.output, dpi=110)
print(args.output)
