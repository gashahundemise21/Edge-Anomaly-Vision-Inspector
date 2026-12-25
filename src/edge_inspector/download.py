"""Download MVTec AD categories from the official MVTec server."""

import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
CATEGORIES = (
    "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw "
    "tile toothbrush transistor wood zipper"
).split()


def download_category(category: str, root: Path) -> Path:
    """Fetch and unpack one category. Does nothing if it is already complete."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}; choose from {CATEGORIES}")
    root = Path(root)
    done = root / category / ".complete"
    if done.exists():
        return done.parent
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{category}.tar.xz"
    request = urllib.request.Request(
        f"{BASE_URL}/{category}.tar.xz", headers={"User-Agent": "Mozilla/5.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as out:
        expected = int(response.headers.get("Content-Length", 0))
        while chunk := response.read(1 << 20):
            out.write(chunk)
    if expected and archive.stat().st_size != expected:
        raise OSError(f"{archive} is incomplete; run the download again")
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")  # rejects paths that escape `root`
    archive.unlink()
    done.touch()
    return done.parent


def download(categories, root: Path, workers: int = 4) -> None:
    with ThreadPoolExecutor(workers) as pool:
        for path in pool.map(lambda c: download_category(c, root), categories):
            print(f"ready: {path}", flush=True)
