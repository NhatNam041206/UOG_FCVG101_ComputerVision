"""Task 3 checks: each mode in src.assistant returns a ModeResult with uint8 images and numbers."""
import cv2
import numpy as np
import pytest

from src.assistant import MODES, ModeResult, run_mode
from src.config import load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def scene():
    """Textured 640x480 BGR image with rectangles and checkerboard-like features."""
    rng = np.random.default_rng(7)
    image = np.full((480, 640, 3), 190, np.uint8)
    for row in range(0, 480, 40):
        for col in range(0, 640, 40):
            if ((row // 40) + (col // 40)) % 2 == 0:
                image[row:row + 40, col:col + 40] = 60
    for _ in range(30):
        x, y = int(rng.integers(20, 580)), int(rng.integers(20, 420))
        colour = tuple(int(c) for c in rng.integers(20, 240, 3))
        cv2.rectangle(image, (x, y), (x + 25, y + 18), colour, -1)
    return image


def _assert_mode_result(result):
    assert isinstance(result, ModeResult)
    assert len(result.images) >= 1
    for img in result.images.values():
        assert isinstance(img, np.ndarray) and img.dtype == np.uint8
    assert isinstance(result.numbers, dict) and len(result.numbers) >= 1


def test_modes_table_complete():
    assert set(MODES) == {"undistort", "filter", "frequency", "edges", "features", "classify"}


def test_undistort_mode(cfg, scene):
    if not (cfg.paths.artifacts / "calibration.npz").is_file():
        pytest.skip("artifacts/calibration.npz not found")
    result = run_mode("undistort", scene, cfg)
    _assert_mode_result(result)
    assert len(result.images) >= 2
    assert {"fx", "fy", "cx", "cy", "k1", "k2"} <= set(result.numbers)
    with pytest.raises(ValueError):
        run_mode("undistort", scene[:200, :300], cfg)


def test_filter_mode(cfg, scene):
    small = scene[:120, :160]
    result = run_mode("filter", small, cfg, params={"ksize": 5, "sigma": 1.0})
    _assert_mode_result(result)
    assert {"box", "gaussian", "median"} <= {k.lower() for k in result.images}


def test_frequency_mode(cfg, scene):
    small = scene[:120, :160]
    result = run_mode("frequency", small, cfg, params={"kind": "lowpass", "radius": 20, "profile": "gaussian"})
    _assert_mode_result(result)
    assert len(result.images) >= 2


def test_edges_mode(cfg, scene):
    small = scene[:120, :160]
    result = run_mode("edges", small, cfg, params={"low": 60, "high": 140})
    _assert_mode_result(result)
    assert len(result.images) >= 2
    assert "edge_density" in result.numbers


def test_features_mode(cfg, scene):
    small_1 = scene[:160, :200]
    shift = np.float32([[1, 0, 12], [0, 1, 8]])
    small_2 = cv2.warpAffine(small_1, shift, (200, 160), borderValue=(190, 190, 190))
    result = run_mode("features", small_1, cfg, image_2=small_2)
    _assert_mode_result(result)
    assert "good_matches" in result.numbers
    with pytest.raises(ValueError):
        run_mode("features", small_1, cfg, image_2=None)


def test_classify_mode(cfg, scene):
    pytest.importorskip("torch")
    if not (cfg.paths.artifacts / "model.pth").is_file():
        pytest.skip("artifacts/model.pth not found")
    small = scene[:160, :160]
    result = run_mode("classify", small, cfg)
    _assert_mode_result(result)
    assert "label" in result.numbers and "score" in result.numbers
    assert "softmax" in result.message.lower()
