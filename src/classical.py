"""[2C][2M] Task 2 - classical and machine-learning baselines (rubric 1.3, 2.2, 2.3).

Flow:  ladder.run_ladder(cfg)
         -> [2C.1] extract_classical_features   preprocessed image -> colour + shape (HOG) + texture (LBP) + edge density
         -> [2C.2] fit_classical_baseline        standardise + k-nearest-neighbour (nothing is learned, the floor)
         -> [2M.1] fit_ml_baselines              logistic regression / SVM / random forest on the SAME features
         -> [2M.2] bag of visual words           SIFT or ORB descriptors (Task 1B [1B.5a]) -> k-means vocabulary -> histogram
         -> [2M.3] fit_bovw_baseline             SVM on the visual-word histograms

Every rung returns a RungResult with test predictions, so error_analysis can look at any of them.
Feature extraction runs in parallel on the CPU (joblib); nothing here needs a GPU.
"""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines import BASELINE_GRIDS, extract_handcrafted_features, fit_baseline, handcrafted_feature_groups
from src.edges import compute_edges
from src.features import detect_keypoints
from src.io_utils import read_image
from src.preprocess import preprocess_image

ML_MODEL_NAMES = {"logreg": "logistic regression", "svm": "SVM (RBF kernel)", "rf": "random forest"}


@dataclass
class RungResult:
    """One scored model on one rung of the ladder."""
    rung: str                       # "2C classical", "2M machine learning", "2D deep"
    name: str
    features: str
    params: dict
    val_macro_f1: float
    test_accuracy: float
    test_macro_f1: float
    fit_seconds: float
    test_predicted: np.ndarray = field(default=None, repr=False)     # integer labels, one per test image
    model: object = field(default=None, repr=False)


def feature_groups(with_edges=True):
    """Names and lengths of the feature families in vector order (for importance tables)."""
    groups = dict(handcrafted_feature_groups())
    if with_edges:
        groups["edges (Canny density)"] = 3
    return groups


# ----------------------------------------------------------------------------------------------------------- [2C.1]
def extract_classical_features(bgr, recipe=None, edge_low=80, edge_high=160, ring_fraction=0.25):
    """[2C.1] Hand-designed descriptor of one photo: colour + shape + texture + edge density.

    Purpose:  The pre-deep-learning way to describe a flower, built from Task 1B ideas (gradients, edges, filters).
    Flow:     called by build_feature_matrix()
              -> [2P.R] preprocess_image -> baselines.extract_handcrafted_features (HSV histogram, HOG, LBP)
              -> [1B.4] compute_edges (Canny) for the edge densities
    Method:   colour 256 + HOG 1764 + LBP 256 values, then three Canny edge densities on the 128 px centre square:
              whole image, centre (inner half) and border ring. A tidy flower has edges in the centre; a cluttered
              background has them in the ring.

    Inputs:
        bgr:           uint8 (H, W, 3), the raw photo.
        recipe:        preprocessing recipe for [2P.R] (None = raw).
        edge_low/high: Canny thresholds.
        ring_fraction: width of the border ring as a share of the side.

    Returns:
        np.ndarray float32 (2279,)
    """
    processed = preprocess_image(bgr, recipe)
    descriptor = extract_handcrafted_features(processed)
    side = 128
    height, width = processed.shape[:2]
    scale = side / min(height, width)
    resized = cv2.resize(processed, (max(side, round(width * scale)), max(side, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - side) // 2, (resized.shape[1] - side) // 2
    gray = cv2.cvtColor(resized[top:top + side, left:left + side], cv2.COLOR_BGR2GRAY)
    canny = compute_edges(gray, low=edge_low, high=edge_high).canny > 0
    margin = int(round(side * ring_fraction))
    inner = canny[margin:side - margin, margin:side - margin]
    ring_pixels = canny.size - inner.size
    ring_density = (canny.sum() - inner.sum()) / max(ring_pixels, 1)
    return np.concatenate([descriptor, np.array([canny.mean(), inner.mean(), ring_density], np.float32)]).astype(np.float32)


def _feature_job(path, recipe, edge_low, edge_high, ring_fraction):
    return extract_classical_features(read_image(path), recipe, edge_low, edge_high, ring_fraction)


def build_feature_matrix(paths, recipe, edge_low=80, edge_high=160, ring_fraction=0.25, n_jobs=-1):
    """[2C.1b] Extract the classical descriptor for many images in parallel.

    Flow:     called by ladder.run_classical_stages()  ->  [2C.1] per image

    Inputs:
        paths: list of image paths.
        recipe, edge_low, edge_high, ring_fraction: as in [2C.1].
        n_jobs: processes (-1 = all cores).

    Returns:
        np.ndarray float32 (N, 2279)

    Raises:
        ValueError: empty path list.
    """
    if len(paths) == 0:
        raise ValueError("[2C.1b] no image paths given")
    rows = Parallel(n_jobs=n_jobs)(delayed(_feature_job)(p, recipe, edge_low, edge_high, ring_fraction) for p in paths)
    return np.stack(rows)


def _score(rung, name, features, params, model, fit_seconds, x_val, y_val, x_test, y_test):
    predicted = model.predict(x_test)
    return RungResult(rung=rung, name=name, features=features, params=params,
                      val_macro_f1=float(f1_score(y_val, model.predict(x_val), average="macro")),
                      test_accuracy=float(accuracy_score(y_test, predicted)),
                      test_macro_f1=float(f1_score(y_test, predicted, average="macro")),
                      fit_seconds=round(fit_seconds, 2), test_predicted=predicted, model=model)


# ----------------------------------------------------------------------------------------------------------- [2C.2]
def fit_classical_baseline(x_train, y_train, x_val, y_val, x_test, y_test, k=5, features="hand-crafted"):
    """[2C.2] Nearest-neighbour classification on standardised hand-made features: the floor of the ladder.

    Purpose:  Nothing is learned: a test image gets the majority label of its k most similar training images. Any
              later rung that does not beat this is not worth its cost.
    Flow:     called by ladder.run_classical_stages()   previous: [2C.1]   next: [2M.1]
    Method:   StandardScaler (so colour, HOG and LBP columns weigh comparably) + KNeighborsClassifier(k).

    Inputs:
        x_*, y_*: feature matrices and integer labels of train / val / test.
        k:        neighbours.
        features: label for the table.

    Returns:
        RungResult.
    """
    started = time.perf_counter()
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(x_train, y_train)
    return _score("2C classical", f"{k}-nearest neighbour", features, {"k": k}, model, time.perf_counter() - started,
                  x_val, y_val, x_test, y_test)


# ----------------------------------------------------------------------------------------------------------- [2M.1]
def fit_ml_baselines(x_train, y_train, x_val, y_val, x_test, y_test, models=("logreg", "svm", "rf"),
                     features="hand-crafted"):
    """[2M.1] Train classic ML classifiers on the same features and pick each one's setting on validation.

    Purpose:  Separate "better features" from "better classifier": same descriptor as [2C.2], but a learned decision rule.
    Flow:     called by ladder.run_classical_stages()   previous: [2C.2]   next: [2M.2]
              -> baselines.fit_baseline (grid on validation, test scored once)

    Inputs:
        x_*, y_*: as in [2C.2].
        models:   subset of "logreg", "svm", "rf".
        features: label for the table.

    Returns:
        list of RungResult, one per model.

    Raises:
        ValueError: unknown model key.
    """
    unknown = [m for m in models if m not in ML_MODEL_NAMES]
    if unknown:
        raise ValueError(f"[2M.1] unknown model(s) {unknown}, use {sorted(ML_MODEL_NAMES)}")
    results = []
    for key in models:
        fitted = fit_baseline(ML_MODEL_NAMES[key], features, x_train, y_train, x_val, y_val, x_test, y_test)
        predicted = fitted.model.predict(x_test)
        results.append(RungResult(rung="2M machine learning", name=ML_MODEL_NAMES[key], features=features,
                                  params=fitted.params, val_macro_f1=fitted.val_macro_f1,
                                  test_accuracy=fitted.test_accuracy, test_macro_f1=fitted.test_macro_f1,
                                  fit_seconds=fitted.fit_seconds, test_predicted=predicted, model=fitted.model))
    return results


# ----------------------------------------------------------------------------------------------------------- [2M.2]
def _descriptor_job(path, recipe, detector, max_features, image_size):
    processed = preprocess_image(read_image(path), recipe, skip=("resize",))
    height, width = processed.shape[:2]
    scale = image_size / max(height, width)
    gray = cv2.cvtColor(cv2.resize(processed, (max(1, round(width * scale)), max(1, round(height * scale))),
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    _, descriptors = detect_keypoints(gray, detector=detector, max_features=max_features)
    return None if descriptors is None else descriptors.astype(np.float32)


def extract_local_descriptors(paths, recipe, detector="sift", max_features=300, image_size=160, n_jobs=-1):
    """[2M.2a] SIFT (or ORB) descriptors for many images, from Task 1B [1B.5a].

    Flow:     called by ladder.run_classical_stages()  ->  features.detect_keypoints per image

    Inputs:
        paths:        image paths.
        recipe:       preprocessing recipe (the resize step is skipped, descriptors use image_size instead).
        detector:     "sift" or "orb".
        max_features: keypoints kept per image.
        image_size:   long side in px before detection.
        n_jobs:       processes.

    Returns:
        list of float32 arrays (n_keypoints, 128 or 32), None where nothing was found.
    """
    return Parallel(n_jobs=n_jobs)(delayed(_descriptor_job)(p, recipe, detector, max_features, image_size)
                                   for p in paths)


def build_bovw_vocabulary(descriptors, vocab_size=200, seed=42, max_samples=200000):
    """[2M.2b] Cluster training descriptors into visual words with mini-batch k-means.

    Purpose:  A "word" is the centre of a cluster of similar local patches (a petal tip, a stamen, a leaf edge).
    Flow:     called by ladder.run_classical_stages()   next: [2M.2c] bovw_histogram
    Method:   TRAIN descriptors only (the vocabulary never sees val or test), subsampled to max_samples rows.

    Inputs:
        descriptors: list of arrays from [2M.2a] (None entries are skipped).
        vocab_size:  number of visual words.
        seed:        random seed.
        max_samples: cap on rows used for clustering.

    Returns:
        fitted MiniBatchKMeans.

    Raises:
        ValueError: no descriptors at all.
    """
    stacked = [d for d in descriptors if d is not None and len(d)]
    if not stacked:
        raise ValueError("[2M.2b] no local descriptors found in the training images")
    rows = np.concatenate(stacked)
    rng = np.random.default_rng(seed)
    if len(rows) > max_samples:
        rows = rows[rng.choice(len(rows), max_samples, replace=False)]
    clusters = min(vocab_size, len(rows))
    return MiniBatchKMeans(n_clusters=clusters, random_state=seed, n_init=3, batch_size=2048).fit(rows)


def bovw_histogram(descriptors, vocabulary):
    """[2M.2c] Count how often each visual word appears in one image (L1-normalised, then square-rooted).

    Flow:     called by ladder.run_classical_stages()   previous: [2M.2b]

    Inputs:
        descriptors: array (n, d) or None.
        vocabulary:  fitted k-means from [2M.2b].

    Returns:
        np.ndarray float32 (vocab_size,); zeros when the image had no keypoints.
    """
    size = vocabulary.n_clusters
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(size, np.float32)
    counts = np.bincount(vocabulary.predict(descriptors), minlength=size).astype(np.float32)
    return np.sqrt(counts / counts.sum())


# ----------------------------------------------------------------------------------------------------------- [2M.3]
def fit_bovw_baseline(h_train, y_train, h_val, y_val, h_test, y_test, detector="sift"):
    """[2M.3] SVM on bag-of-visual-words histograms.

    Purpose:  Reuses Task 1B interest points as the feature source: a different view from colour/HOG/LBP.
    Flow:     called by ladder.run_classical_stages()   previous: [2M.2]

    Inputs:
        h_*, y_*: histograms (N, vocab_size) and labels for train / val / test.
        detector: "sift" or "orb" (label only).

    Returns:
        RungResult.
    """
    fitted = fit_baseline("SVM (RBF kernel)", f"bag of {detector.upper()} words", h_train, y_train, h_val, y_val,
                          h_test, y_test)
    return RungResult(rung="2M machine learning", name=f"SVM + bag of {detector.upper()} words",
                      features=f"{detector.upper()} visual words", params=fitted.params,
                      val_macro_f1=fitted.val_macro_f1, test_accuracy=fitted.test_accuracy,
                      test_macro_f1=fitted.test_macro_f1, fit_seconds=fitted.fit_seconds,
                      test_predicted=fitted.model.predict(h_test), model=fitted.model)
