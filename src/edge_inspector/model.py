"""PatchCore (Roth et al., CVPR 2022), written from scratch in PyTorch.

1. A frozen ImageNet CNN turns each image into a grid of patch features.
2. A greedy coreset keeps a small, evenly spread subset of the good patches: the memory bank.
3. At test time, a patch's anomaly score is its distance to the nearest patch in the bank.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from .runtime import IMAGE_SIZE

BACKBONES = {
    "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    "wide_resnet50_2": torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1,
}


def best_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PatchFeatures(nn.Module):
    """Image in [0, 1] -> one feature vector per 8x8 pixel cell."""

    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()
        weights = BACKBONES[backbone] if pretrained else None
        net = torchvision.models.get_model(backbone, weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval().requires_grad_(False)

    def forward(self, image):
        mid = self.layer2(self.stem((image - self.mean) / self.std))
        deep = self.layer3(mid)
        # A 3x3 average gives every patch some context and tolerance to small shifts.
        mid = F.avg_pool2d(mid, 3, 1, 1)
        deep = F.avg_pool2d(deep, 3, 1, 1)
        deep = F.interpolate(deep, scale_factor=2.0, mode="bilinear", align_corners=False)
        return torch.cat([mid, deep], 1)  # B, C, H, W


def greedy_coreset(features: torch.Tensor, count: int, seed: int = 0, dim: int = 128):
    """Indices of `count` rows chosen by farthest-point sampling (k-center greedy).

    Distances are computed in a random projection, which roughly preserves them
    (Johnson-Lindenstrauss) and makes each step much cheaper.
    """
    total = len(features)
    if not 0 < count <= total:
        raise ValueError(f"count must be in 1..{total}, got {count}")
    generator = torch.Generator().manual_seed(seed)
    if features.shape[1] > dim:
        projection = torch.randn(features.shape[1], dim, generator=generator) / dim**0.5
        features = features @ projection.to(features)
    chosen = torch.empty(count, dtype=torch.long, device=features.device)
    current = torch.randint(total, (1,), generator=generator).to(features.device)
    nearest = torch.full((total,), float("inf"), device=features.device)
    for i in range(count):
        chosen[i] = current[0]
        distance = (features - features[current]).square().sum(1)
        nearest = torch.minimum(nearest, distance)
        nearest[current] = -1.0  # never pick the same row twice
        current = nearest.argmax().view(1)
    return chosen.cpu()


def gaussian_kernel(sigma: float) -> torch.Tensor:
    radius = int(3 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()


class PatchCore(nn.Module):
    """Returns (score, map). The whole module, memory bank included, exports to ONNX."""

    def __init__(self, backbone="resnet18", image_size=IMAGE_SIZE, sigma=4.0, pretrained=True):
        super().__init__()
        self.backbone, self.image_size, self.sigma = backbone, image_size, sigma
        self.features = PatchFeatures(backbone, pretrained)
        self.register_buffer("bank", torch.empty(0))
        self.register_buffer("bank_sq", torch.empty(0))
        self.register_buffer("kernel", gaussian_kernel(sigma))
        self.threshold = float("nan")

    def set_bank(self, bank: torch.Tensor):
        self.bank = bank.float().contiguous()
        self.bank_sq = self.bank.square().sum(1)

    def forward(self, image):
        grid = self.features(image)
        batch, channels, height, width = grid.shape
        patches = grid.permute(0, 2, 3, 1).reshape(-1, channels)
        # |a-b|^2 = |a|^2 + |b|^2 - 2ab: one matrix product, which every runtime does fast.
        squared = patches.square().sum(1, keepdim=True) + self.bank_sq - 2 * patches @ self.bank.T
        distance = squared.amin(1).clamp_min(0).sqrt().view(batch, 1, height, width)
        score = distance.flatten(1).amax(1)
        size = (self.image_size, self.image_size)
        full = F.interpolate(distance, size=size, mode="bilinear", align_corners=False)
        radius = self.kernel.numel() // 2
        full = F.pad(full, (radius,) * 4, mode="reflect")
        full = F.conv2d(full, self.kernel.view(1, 1, 1, -1))
        full = F.conv2d(full, self.kernel.view(1, 1, -1, 1))
        return score, full[:, 0]

    @property
    def device(self):
        return self.features.mean.device

    @torch.inference_mode()
    def fit(self, tensors, coreset_ratio=0.01, seed=0, batch_size=16):
        """Build the memory bank from a list of good-part tensors."""
        chunks = []
        for i in range(0, len(tensors), batch_size):
            batch = torch.from_numpy(np.stack(tensors[i : i + batch_size])).to(self.device)
            chunks.append(self.features(batch).permute(0, 2, 3, 1).flatten(0, 2).cpu())
        features = torch.cat(chunks)
        count = max(1, round(len(features) * coreset_ratio))
        # Project in pieces on the CPU, then run the greedy loop on the accelerator.
        index = greedy_coreset(_project(features, seed).to(self.device), count, seed)
        self.set_bank(features[index].to(self.device))
        return self

    @torch.inference_mode()
    def predict(self, tensors, batch_size=8):
        scores, maps = [], []
        for i in range(0, len(tensors), batch_size):
            batch = torch.from_numpy(np.stack(tensors[i : i + batch_size])).to(self.device)
            score, full = self(batch)
            scores.append(score.cpu().numpy())
            maps.append(full.cpu().numpy())
        return np.concatenate(scores), np.concatenate(maps)

    def calibrate(self, tensors, sigmas=3.0):
        """Threshold = mean + 3 std of the scores of held-out good parts."""
        scores, _ = self.predict(tensors)
        self.threshold = float(scores.mean() + sigmas * scores.std(ddof=1))
        return self.threshold

    def save(self, path, **extra):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(
            backbone=self.backbone,
            image_size=self.image_size,
            sigma=self.sigma,
            threshold=self.threshold,
            **extra,
        )
        np.savez(path, bank=self.bank.cpu().numpy(), meta=json.dumps(meta))

    @classmethod
    def load(cls, path, pretrained=True):
        with np.load(path, allow_pickle=False) as data:
            bank, meta = torch.from_numpy(data["bank"]), json.loads(str(data["meta"]))
        model = cls(meta["backbone"], meta["image_size"], meta["sigma"], pretrained)
        model.set_bank(bank)
        model.threshold = meta["threshold"]
        model.meta = meta
        return model


def _project(features, seed, dim=128):
    if features.shape[1] <= dim:
        return features
    generator = torch.Generator().manual_seed(seed)
    return features @ (torch.randn(features.shape[1], dim, generator=generator) / dim**0.5)
