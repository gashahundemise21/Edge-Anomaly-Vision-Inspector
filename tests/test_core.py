"""Fast tests: no dataset and no downloaded weights needed."""

import cv2
import numpy as np
import pytest
import torch

from edge_inspector import data
from edge_inspector.export import export_onnx, quantize_int8
from edge_inspector.metrics import evaluate, pro_score
from edge_inspector.model import PatchCore, greedy_coreset
from edge_inspector.runtime import Inspector, overlay, preprocess


def texture(seed, defect=False):
    rng = np.random.default_rng(seed)
    image = np.full((300, 300, 3), 120, np.uint8)
    image[::20] = 170
    image = np.clip(image + rng.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    if defect:
        cv2.circle(image, (220, 80), 22, (250, 20, 20), -1)
    return image


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    net = PatchCore("resnet18", pretrained=False)
    net.fit([preprocess(texture(i)) for i in range(6)], coreset_ratio=0.05)
    net.calibrate([preprocess(texture(i)) for i in range(50, 60)])
    return net


@pytest.fixture(scope="module")
def onnx_path(model, tmp_path_factory):
    return export_onnx(model, tmp_path_factory.mktemp("m") / "m.onnx", "demo")


def test_coreset_is_unique_and_covers_every_cluster():
    centres = torch.eye(5) * 100
    points = centres.repeat_interleave(50, 0) + torch.randn(250, 5) * 0.1
    index = greedy_coreset(points, 5)
    assert sorted((index // 50).tolist()) == [0, 1, 2, 3, 4]
    assert len(set(greedy_coreset(points, 250).tolist())) == 250


def test_coreset_handles_duplicate_rows():
    assert len(set(greedy_coreset(torch.zeros(10, 3), 10).tolist())) == 10


def test_distance_matches_brute_force(model):
    batch = torch.from_numpy(preprocess(texture(99))[None])
    patches = model.features(batch).permute(0, 2, 3, 1).flatten(0, 2)
    expected = (
        torch.cdist(
            patches.double(), model.bank.double(), compute_mode="donot_use_mm_for_euclid_dist"
        )
        .amin(1)
        .max()
    )
    score, full = model(batch)
    assert score.item() == pytest.approx(expected.item(), rel=1e-2)
    assert full.shape == (1, 256, 256)


def test_defect_is_flagged_and_located(model):
    scores, maps = model.predict([preprocess(texture(70)), preprocess(texture(71, True))])
    assert scores[1] > model.threshold and scores[1] > 2 * scores[0]
    row, column = np.unravel_index(maps[1].argmax(), maps[1].shape)
    scale = 256 / 300
    assert abs(column - 220 * scale) < 30 and abs(row - 80 * scale) < 30


def test_save_and_load_give_the_same_scores(model, tmp_path):
    model.save(tmp_path / "m.npz")
    loaded = PatchCore.load(tmp_path / "m.npz", pretrained=False)
    loaded.features.load_state_dict(model.features.state_dict())
    batch = [preprocess(texture(5, True))]
    np.testing.assert_allclose(loaded.predict(batch)[0], model.predict(batch)[0], rtol=1e-5)
    assert loaded.threshold == model.threshold


def test_onnx_matches_pytorch(model, onnx_path):
    inspector = Inspector(onnx_path)
    assert inspector.threshold == pytest.approx(model.threshold)
    assert inspector.category == "demo"
    for image in (texture(80), texture(81, True)):
        tensor = preprocess(image)
        score, full = inspector.run_batch(tensor[None])
        want_score, want_full = model.predict([tensor])
        np.testing.assert_allclose(score, want_score, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(full, want_full, rtol=2e-2, atol=2e-2)


def test_int8_still_separates_good_from_bad(onnx_path, tmp_path):
    tensors = [preprocess(texture(i)) for i in range(4)]
    path = quantize_int8(onnx_path, tmp_path / "q.onnx", tensors)
    assert path.stat().st_size < onnx_path.stat().st_size / 2
    inspector = Inspector(path)
    assert inspector(texture(91, True)).score > inspector(texture(90)).score


def test_result_heatmap_matches_the_input_size(onnx_path):
    image = cv2.resize(texture(1, True), (500, 320))
    result = Inspector(onnx_path)(image)
    assert result.heatmap.shape == (320, 500)
    assert overlay(image, result.heatmap, result.threshold).shape == image.shape


def test_preprocess_rejects_wrong_input():
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10, 3), np.float32))


def test_pro_perfect_random_and_missed_region():
    masks = np.zeros((2, 64, 64), bool)
    masks[0, 5:40, 5:40] = True  # one large region
    masks[1, 50:54, 50:54] = True  # one small region
    assert pro_score(masks, masks.astype(float)) == pytest.approx(1.0, abs=1e-3)
    noise = np.random.default_rng(0).random(masks.shape)
    assert pro_score(masks, noise) == pytest.approx(0.15, abs=0.05)
    missed = masks.astype(float)
    missed[1] = 0  # the small region counts for half, despite its size
    assert pro_score(masks, missed) == pytest.approx(0.5, abs=0.01)


def test_evaluate_applies_the_threshold():
    masks = np.zeros((4, 8, 8), bool)
    masks[2:, 2:4, 2:4] = True
    report = evaluate([0, 0, 1, 1], [1, 3, 2.5, 4], masks, masks + 0.0, threshold=2)
    assert report["recall"] == 1.0 and report["false_alarm_rate"] == 0.5


def test_dataset_layout_and_split(tmp_path):
    def write(path, array):
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), array)

    for i in range(40):
        write(tmp_path / f"train/good/{i:03}.png", texture(i))
    write(tmp_path / "test/good/000.png", texture(1))
    write(tmp_path / "test/spot/000.png", texture(1, True))
    mask = np.zeros((300, 300), np.uint8)
    mask[100:200] = 255
    write(tmp_path / "ground_truth/spot/000_mask.png", mask)

    good, bad = data.test_samples(tmp_path)
    assert (good.label, bad.label) == (0, 1)
    assert not good.mask().any()
    assert bad.mask().mean() == pytest.approx(1 / 3, abs=0.01)
    samples = data.train_samples(tmp_path)
    fit, held_out = data.split_calibration(samples)
    assert len(held_out) == 10
    assert set(fit) | set(held_out) == set(samples) and not set(fit) & set(held_out)
