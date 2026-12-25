# Edge Anomaly Vision Inspector

Finds manufacturing defects after seeing **only good parts**, shows where they are, and runs
from a single 6–8 MB ONNX file without PyTorch.

![Photo, true defect and model output for seven products](docs/examples.png)

*Each column is the test image with the **median** defect score for that product, not a
hand-picked success. White outlines mark pixels above the alarm threshold.*

| | ResNet-18, INT8 |
|---|---|
| Image AUROC, mean of 15 MVTec AD categories | **0.977** |
| CPU time per image, Apple M1, 4 threads | **10–14 ms** |
| Model file, memory bank included | **6–8 MB** |
| Defect images needed for training | **0** |

## Why this approach

Factories have thousands of photos of good parts and very few of defects, and the next defect
may look like nothing seen before. This project learns what "normal" looks like and flags
anything far from it. It is a from-scratch PyTorch implementation of
[PatchCore](https://arxiv.org/abs/2106.08265) (Roth et al., CVPR 2022), simplified so the
complete model, including the nearest-neighbour search, fits in one ONNX graph.
[docs/DESIGN.md](docs/DESIGN.md) explains each decision.

## Quick start

```bash
git clone https://github.com/gashahundemise21/Edge-Anomaly-Vision-Inspector
cd Edge-Anomaly-Vision-Inspector
python -m venv .venv && source .venv/bin/activate
pip install -e ".[train,demo,dev]"

edge-inspector download bottle        # from the official MVTec server
edge-inspector export bottle --int8   # train on good parts, write ONNX files
edge-inspector predict models/resnet18/bottle.int8.onnx data/mvtec/bottle/test/*/000.png --save out
python app.py                         # web demo at http://127.0.0.1:7860
```

On a device, `pip install .` is enough: NumPy, OpenCV and ONNX Runtime.

```python
from edge_inspector.runtime import Inspector, read_rgb

result = Inspector("bottle.int8.onnx")(read_rgb("photo.png"))
result.is_defective, result.score, result.heatmap
```

## Accuracy

MVTec AD test set, float32, 256×256 input, 1% coreset, one seed.

| Category | Image AUROC | Pixel AUROC | PRO | Defects caught | False alarms | WRN-50 image AUROC | WRN-50 PRO |
|---|---|---|---|---|---|---|---|
| bottle | 1.000 | 0.982 | 0.935 | 100% | 0% | 1.000 | 0.945 |
| cable | 0.988 | 0.983 | 0.936 | 79% | 0% | 0.994 | 0.942 |
| capsule | 0.980 | 0.988 | 0.924 | 64% | 0% | 0.995 | 0.928 |
| carpet | 0.979 | 0.988 | 0.944 | 97% | 25% | 0.989 | 0.948 |
| grid | 0.962 | 0.972 | 0.857 | 77% | 5% | 0.972 | 0.878 |
| hazelnut | 1.000 | 0.987 | 0.947 | 99% | 0% | 1.000 | 0.955 |
| leather | 1.000 | 0.992 | 0.972 | 100% | 9% | 1.000 | 0.967 |
| metal nut | 0.999 | 0.984 | 0.940 | 98% | 0% | 0.998 | 0.942 |
| pill | 0.946 | 0.972 | 0.931 | 60% | 0% | 0.961 | 0.945 |
| screw | 0.931 | 0.989 | 0.943 | 58% | 0% | 0.929 | 0.917 |
| tile | 0.997 | 0.947 | 0.833 | 76% | 0% | 1.000 | 0.868 |
| toothbrush | 0.936 | 0.989 | 0.898 | 100% | 25% | 0.917 | 0.875 |
| transistor | 0.983 | 0.948 | 0.896 | 95% | 12% | 1.000 | 0.947 |
| wood | 0.995 | 0.934 | 0.883 | 98% | 5% | 0.985 | 0.872 |
| zipper | 0.965 | 0.987 | 0.950 | 93% | 6% | 0.988 | 0.951 |
| **mean** | 0.977 | 0.976 | 0.919 | 86% | 6% | 0.982 | 0.925 |

The first five columns are ResNet-18; WRN-50 is the larger Wide ResNet-50-2. "Defects caught"
and "False alarms" use the automatic threshold, which is set on held-out **good training
images** and never on test data.

## Speed

Median time per image on an Apple M1 CPU with ONNX Runtime, excluding file reading and resizing.

| Model | Size | 1 thread | 4 threads |
|---|---|---|---|
| ResNet-18 float32, bottle | 14.0 MB | 62.6 ms | 18.4 ms |
| ResNet-18 **INT8**, bottle | 5.8 MB | 31.4 ms | **10.1 ms** |
| ResNet-18 float32, hazelnut | 16.5 MB | 76.1 ms | 22.6 ms |
| ResNet-18 **INT8**, hazelnut | 8.2 MB | 44.9 ms | **14.3 ms** |
| WRN-50 float32, bottle | 110.8 MB | 332.8 ms | 103.4 ms |
| WRN-50 **INT8**, bottle | 36.7 MB | 144.6 ms | 47.0 ms |

Hazelnut has more training images, so its memory bank is larger and slower to search. Across all
15 categories, INT8 leaves ResNet-18's mean image AUROC unchanged (0.977) and moves defects
caught from 86.3% to 85.5%.

## Limitations

- **The automatic threshold is strict.** It misses about 40% of defective pills and screws, and
  raises false alarms on 25% of good carpets and toothbrushes. Use `--sigmas` to trade one for the
  other, and set it with real production images before relying on it.
- Tiny defects suffer most, because the input is 256×256 and each patch covers 8×8 pixels.
- Speed was measured on an M1 laptop, not on a Raspberry Pi or Jetson.
- Each product needs its own model and a fixed camera setup.
- Accuracy is slightly below the PatchCore paper, which reports about 0.99 with WRN-50. This version
  leaves out the paper's score re-weighting and does not crop images, among other differences.

## Reproduce

```bash
edge-inspector download
edge-inspector evaluate --output results/resnet18.json
edge-inspector evaluate --backbone wide_resnet50_2 --output results/wide_resnet50_2.json
edge-inspector export --int8 && edge-inspector benchmark
pytest
```

Raw numbers are in [`results/`](results). The tests need neither the dataset nor pretrained weights.

## Licences

Code: MIT. The [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
(Bergmann et al., CVPR 2019) is CC BY-NC-SA 4.0, for non-commercial use. It is not included here,
apart from the sample images in `docs/examples.png`, which are adapted from it under the same licence.
