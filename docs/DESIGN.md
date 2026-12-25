# Design notes

## Pipeline

```
photo -> resize 256x256 -> frozen CNN (layer2 + layer3) -> 32x32 grid of patch features
      -> distance to nearest patch in the memory bank -> 32x32 distances
           -> maximum                 = image score -> compare with threshold
           -> upsample, Gaussian blur = heatmap
```

## Decisions

**Why a frozen ImageNet CNN?** Its middle layers already describe texture and shape. "Training"
is then one pass over the good images: no gradients, no defect labels, under two minutes a product.

**Why layers 2 and 3?** Layer 1 only sees edges and colour. Layer 4 is tied to ImageNet classes and
is too coarse to locate a scratch. Layers 2 and 3 balance detail and meaning.

**Why a coreset?** 200 images give about 200,000 patches, too many to search on a device. Greedy
farthest-point sampling keeps 1% of them, always adding the patch that is worst covered so far. Rare
but normal patches survive, where random sampling would drop them and cause false alarms.
A random projection to 128 dimensions makes each step cheaper while roughly preserving distances
(the Johnson-Lindenstrauss lemma).

**Why brute-force search instead of FAISS?** With a few thousand entries it is a single matrix
product: `|a-b|^2 = |a|^2 + |b|^2 - 2ab`. It exports to standard ONNX operators, so the device needs
no extra library.

**Why quantize only the convolutions?** They account for most of the compute. The nearest distance is
a small difference between large numbers, which 8 bits would damage, so it stays in float32.

**How is the threshold set?** 15% of the good training images (at least 10) are held out of the
memory bank. The threshold is the mean plus three standard deviations of their scores. Scoring images
that are in the bank would give distances near zero and a useless threshold. Test images are never
used. The weak point is small sets: toothbrush has 60 training images, so its estimate is noisy.

**Why three metrics?** Image AUROC asks whether bad parts rank above good ones. Pixel AUROC checks
the location, but large defects dominate it. PRO weights every defect region equally, so it reveals
missed small defects. AUROC ignores the threshold, so recall and false alarms are reported too.

**Why is the heatmap colour tied to the threshold?** Stretching each image to its own range would
paint noise on a perfect part bright red.
