"""Task 2 ladder checks on generated images (no dataset, no GPU, a few seconds)."""
import numpy as np
import pandas as pd
import pytest

from src.classical import extract_classical_features, fit_classical_baseline, fit_ml_baselines
from src.data_pipeline import make_transforms
from src.error_analysis import explain_errors, measure_image_quality, rank_confusions, tag_causes
from src.ladder import merge_recipes
from src.preprocess import (crop_centre, denoise_image, equalise_contrast, preprocess_image, resize_keep_aspect,
                            sharpen_image)


@pytest.fixture
def photo():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (90, 120, 3)).astype(np.uint8)


def test_preprocess_steps_keep_dtype_and_shape(photo):
    assert denoise_image(photo, "median", 3).shape == photo.shape
    assert denoise_image(photo, "gaussian", 5).dtype == np.uint8
    assert equalise_contrast(photo).shape == photo.shape
    assert sharpen_image(photo).shape == photo.shape
    assert crop_centre(photo, 0.5).shape == (45, 60, 3)
    assert resize_keep_aspect(photo, 64).shape == (64, 64, 3)
    assert resize_keep_aspect(photo, 64, square=False).shape[0] == 64


def test_preprocess_recipe_order_and_skip(photo):
    recipe = {"resize": {"short_side": 32}, "centre_crop": {"fraction": 0.5}}      # key order must not matter
    assert preprocess_image(photo, recipe).shape == (32, 32, 3)
    assert preprocess_image(photo, recipe, skip=("resize",)).shape == (45, 60, 3)
    assert preprocess_image(photo, None).shape == photo.shape


def test_preprocess_rejects_bad_input(photo):
    with pytest.raises(ValueError):
        preprocess_image(photo, {"unknown_step": {}})
    with pytest.raises(ValueError):
        denoise_image(photo.astype(np.float32))
    with pytest.raises(ValueError):
        crop_centre(photo, 1.5)


def test_clahe_raises_contrast_of_a_flat_image():
    flat = np.full((64, 64, 3), 120, np.uint8)
    flat[:, 32:] = 135
    assert equalise_contrast(flat).std() > flat.std()


def test_classical_features_length_and_ml_rungs(photo):
    vector = extract_classical_features(photo, {"denoise": {"kind": "median", "ksize": 3}})
    assert vector.shape == (2279,)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 20)); y = np.repeat([0, 1, 2], 20); x[y == 1] += 3; x[y == 2] -= 3
    knn = fit_classical_baseline(x[::2], y[::2], x[1::4], y[1::4], x[3::4], y[3::4], k=3)
    assert knn.test_macro_f1 > 0.8 and len(knn.test_predicted) == len(y[3::4])
    results = fit_ml_baselines(x[::2], y[::2], x[1::4], y[1::4], x[3::4], y[3::4], models=("logreg",))
    assert results[0].rung == "2M machine learning"
    with pytest.raises(ValueError):
        fit_ml_baselines(x, y, x, y, x, y, models=("nonsense",))


def test_error_analysis_tables():
    sharp = np.random.default_rng(2).integers(0, 255, (96, 96, 3)).astype(np.uint8)
    blurred = np.full((96, 96, 3), 128, np.uint8)
    assert measure_image_quality(sharp)["sharpness"] > measure_image_quality(blurred)["sharpness"]
    quality = pd.DataFrame({"sharpness": np.arange(20.0), "contrast": np.arange(20.0)[::-1], "clutter": np.arange(20.0)})
    flags = tag_causes(quality, 25, 25, 75)
    assert flags.blurry.sum() == 5 and flags.cluttered.sum() == 5
    wrong = flags.blurry.to_numpy().copy()                      # every blurry image wrong, no other image wrong
    causes = explain_errors(wrong, flags)
    row = causes[causes.column == "blurry"].iloc[0]
    assert row.verdict == "linked" and row.error_rate_other == 0.0
    pairs = rank_confusions([0, 0, 1, 1, 2], [1, 1, 0, 1, 2], ["a", "b", "c"])
    assert pairs.iloc[0].pair == "a / b" and pairs.iloc[0].errors == 3


def test_targeted_augmentation_names():
    assert make_transforms(32, True, True, targeted=("blur", "low_contrast", "clutter")) is not None
    with pytest.raises(ValueError):
        make_transforms(32, True, True, targeted=("nonsense",))


def test_merge_recipes_does_not_change_inputs():
    base = {"denoise": {"kind": "median", "ksize": 3}}
    merged = merge_recipes(base, {"clahe": {"clip_limit": 2.0, "tile_grid": 8}, "denoise": {"kind": "gaussian", "ksize": 5}})
    assert base["denoise"]["kind"] == "median" and merged["denoise"]["kind"] == "gaussian" and "clahe" in merged
