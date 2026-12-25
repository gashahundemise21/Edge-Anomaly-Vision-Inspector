"""Command line: download, evaluate, export, benchmark, predict."""

import argparse
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .download import CATEGORIES


def _load(samples):
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(lambda s: s.tensor(), samples))


def _fit(args, category):
    """Train and calibrate on good images only."""
    import torch

    from .data import split_calibration, train_samples
    from .model import PatchCore, best_device

    fit, held_out = split_calibration(train_samples(args.data / category), seed=args.seed)
    device = torch.device(args.device) if args.device else best_device()
    model = PatchCore(args.backbone).to(device)
    model.fit(_load(fit), args.coreset, args.seed)
    model.calibrate(_load(held_out), args.sigmas)
    model.save(args.models / args.backbone / f"{category}.npz", category=category)
    return model


def cmd_download(args):
    from .download import download

    download(args.categories, args.data)


def cmd_evaluate(args):
    from .data import test_samples
    from .metrics import evaluate

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for category in args.categories:
        start = time.perf_counter()
        model = _fit(args, category)
        fit_seconds = time.perf_counter() - start
        samples = test_samples(args.data / category)
        scores, maps = model.predict(_load(samples))
        masks = np.stack([s.mask() for s in samples])
        row = evaluate([s.label for s in samples], scores, masks, maps, model.threshold)
        row.update(fit_seconds=round(fit_seconds, 1), bank_size=len(model.bank))
        results[category] = row
        print(
            f"{category:<11} image {row['image_auroc']:.4f}  pixel {row['pixel_auroc']:.4f}  "
            f"PRO {row['pro']:.4f}  recall {row['recall']:.3f}  "
            f"false alarms {row['false_alarm_rate']:.3f}  fit {fit_seconds:.0f}s",
            flush=True,
        )
        keys = ("image_auroc", "pixel_auroc", "pro", "recall", "false_alarm_rate")
        mean = {k: float(np.mean([r[k] for r in results.values()])) for k in keys}
        report = dict(
            backbone=args.backbone,
            coreset=args.coreset,
            seed=args.seed,
            categories=results,
            mean=mean,
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("mean", json.dumps(mean))


def cmd_export(args):
    from .data import split_calibration, train_samples
    from .export import export_onnx, quantize_int8
    from .model import PatchCore

    for category in args.categories:
        saved = args.models / args.backbone / f"{category}.npz"
        model = PatchCore.load(saved) if saved.exists() else _fit(args, category)
        path = export_onnx(model, saved.with_suffix(".onnx"), category)
        print(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
        if args.int8:
            _, held_out = split_calibration(train_samples(args.data / category), seed=args.seed)
            target = quantize_int8(path, saved.with_suffix(".int8.onnx"), _load(held_out[:32]))
            print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")


def _latency(inspector, tensor, runs):
    for _ in range(5):
        inspector.run_batch(tensor)
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        inspector.run_batch(tensor)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def cmd_benchmark(args):
    """Speed and accuracy of the exported files, measured through the edge runtime."""
    from sklearn.metrics import roc_auc_score

    from .data import test_samples
    from .runtime import Inspector

    rows = []
    for category in args.categories:
        samples = test_samples(args.data / category)
        tensors, labels = _load(samples), [s.label for s in samples]
        for suffix in (".onnx", ".int8.onnx"):
            path = args.models / args.backbone / f"{category}{suffix}"
            if not path.exists():
                continue
            row = dict(
                category=category,
                model="int8" if "int8" in suffix else "float32",
                megabytes=round(path.stat().st_size / 1e6, 1),
            )
            for threads in args.threads:
                inspector = Inspector(path, threads=threads)
                p50, p95 = _latency(inspector, tensors[0][None], args.runs)
                row[f"p50_ms_{threads}t"], row[f"p95_ms_{threads}t"] = round(p50, 1), round(p95, 1)
            scores = [float(inspector.run_batch(t[None])[0][0]) for t in tensors]
            row["image_auroc"] = round(float(roc_auc_score(labels, scores)), 4)
            flagged, bad = np.array(scores) > inspector.threshold, np.array(labels, bool)
            row["recall"] = round(float(flagged[bad].mean()), 4)
            row["false_alarm_rate"] = round(float(flagged[~bad].mean()), 4)
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(
        machine=platform.platform(),
        processor=platform.machine(),
        backbone=args.backbone,
        runs=args.runs,
        rows=rows,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def cmd_predict(args):
    import cv2

    from .runtime import Inspector, overlay, read_rgb

    inspector = Inspector(args.model)
    for path in args.images:
        rgb = read_rgb(path)
        result = inspector(rgb)
        verdict = "DEFECT" if result.is_defective else "ok"
        print(f"{verdict:<7} score {result.score:.3f} (threshold {result.threshold:.3f})  {path}")
        if args.save:
            args.save.mkdir(parents=True, exist_ok=True)
            image = overlay(rgb, result.heatmap, result.threshold)
            target = args.save / f"{path.parent.name}_{path.stem}.png"
            cv2.imwrite(str(target), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def build_parser():
    parser = argparse.ArgumentParser(prog="edge-inspector", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name, function, output=None, trains=False):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        sub.add_argument(
            "categories", nargs="*", metavar="category", help="default: all 15 MVTec AD categories"
        )
        sub.add_argument("--data", type=Path, default=Path("data/mvtec"))
        if name != "download":
            sub.add_argument("--models", type=Path, default=Path("models"))
            sub.add_argument(
                "--backbone", default="resnet18", choices=("resnet18", "wide_resnet50_2")
            )
        if trains:
            sub.add_argument("--coreset", type=float, default=0.01)
            sub.add_argument("--seed", type=int, default=0)
            sub.add_argument(
                "--sigmas",
                type=float,
                default=3.0,
                help="threshold strictness; lower catches more defects, raises more alarms",
            )
            sub.add_argument("--device", help="cpu, mps or cuda; default: best available")
        if output:
            sub.add_argument("--output", type=Path, default=Path(output))
        return sub

    add("download", cmd_download)
    add("evaluate", cmd_evaluate, "results/evaluation.json", trains=True)
    add("export", cmd_export, trains=True).add_argument("--int8", action="store_true")
    bench = add("benchmark", cmd_benchmark, "results/benchmark.json")
    bench.add_argument("--runs", type=int, default=100)
    bench.add_argument("--threads", type=int, nargs="+", default=[1, 4])

    predict = commands.add_parser("predict")
    predict.set_defaults(function=cmd_predict)
    predict.add_argument("model", type=Path)
    predict.add_argument("images", type=Path, nargs="+")
    predict.add_argument("--save", type=Path, help="folder for heatmap overlays")
    return parser


def main(argv=None):
    try:  # python.org builds of Python on macOS come without CA certificates
        import certifi

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "categories"):
        unknown = set(args.categories) - set(CATEGORIES)
        if unknown:
            parser.error(f"unknown categories: {', '.join(sorted(unknown))}")
        args.categories = args.categories or list(CATEGORIES)
    args.function(args)
