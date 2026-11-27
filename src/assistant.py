"""[3] Task 3 - the assistant's routing: one user request -> one module -> one result (rubric 3.1, 3.2).

Flow:  app.py / notebook -> [3.1] run_mode(mode, ...) -> MODES[mode] -> Task 1 / Task 2 function -> ModeResult
"""
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from src.calibration import load_calibration, undistort_image
from src.edges import compute_edges
from src.features import match_features
from src.filtering import add_noise, apply_spatial_filters, compare_to_reference
from src.frequency import filter_frequency
from src.inference import load_model, predict
from src.visualize import draw_matches


@dataclass
class ModeResult:
    """What every mode returns to the UI."""
    images: dict = field(default_factory=dict)    # caption -> image (BGR or grayscale uint8)
    numbers: dict = field(default_factory=dict)   # name -> value, shown as a table
    message: str = ""                             # short explanation or warning for the user


def _to_gray(image):
    """Convert BGR uint8 to grayscale uint8, or return a 2D grayscale image unchanged."""
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _scale_uint8(array):
    """Normalise a float array to 0..255 uint8 for display."""
    low, high = float(array.min()), float(array.max())
    if high <= low:
        return np.zeros(array.shape, np.uint8)
    scaled = (array - low) / (high - low) * 255.0
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


@lru_cache(maxsize=2)
def _cached_model(model_path_str, classes_path_str):
    """[3.0] Load and cache the classification model once per artifact path pair."""
    return load_model(model_path_str, classes_path_str)


def undistort_mode(image, cfg, image_2=None, params=None):
    """[3.2a] Undistort an image using the saved camera calibration in artifacts/calibration.npz.

    Purpose:  Remove lens distortion from a frame taken by the calibrated camera (rubric 1.1, 3.2).
    Flow:     called by run_mode("undistort", ...)
              -> calls calibration.load_calibration [1A.6b], calibration.undistort_image [1A.5]
    Method:   checks that the input image matches the calibrated (width, height), then applies
              cv2.getOptimalNewCameraMatrix + cv2.undistort with alpha from params or cfg.task1a.

    Inputs:
        image:   np.ndarray uint8 BGR (H, W, 3) at the calibrated resolution.
        cfg:     config from load_config().
        image_2: unused.
        params:  optional dict {"alpha": float}.

    Returns:
        ModeResult with BEFORE and AFTER images, intrinsics/distortion/RMS numbers, and summary message.

    Raises:
        FileNotFoundError: artifacts/calibration.npz is missing.
        ValueError: image resolution does not match the calibrated camera resolution.
    """
    params = params or {}
    calib_path = cfg.paths.artifacts / "calibration.npz"
    K, dist, (cal_w, cal_h) = load_calibration(calib_path)
    height, width = image.shape[:2]
    if (width, height) != (cal_w, cal_h):
        raise ValueError(f"[3.2a] Image is {width}x{height}, but calibration.npz expects {cal_w}x{cal_h}. "
                         f"Use a frame from the calibrated camera at {cal_w}x{cal_h}.")
    alpha = float(params.get("alpha", cfg.task1a.undistort_alpha))
    undistorted = undistort_image(image, K, dist, alpha=alpha)
    raw_npz = np.load(calib_path)
    rms_px = round(float(raw_npz["rms_px"]), 4) if "rms_px" in raw_npz.files else 0.0
    k1, k2, p1, p2, k3 = [round(float(v), 5) for v in dist.ravel()[:5]]
    numbers = {
        "fx": round(float(K[0, 0]), 2),
        "fy": round(float(K[1, 1]), 2),
        "cx": round(float(K[0, 2]), 2),
        "cy": round(float(K[1, 2]), 2),
        "k1": k1,
        "k2": k2,
        "p1": p1,
        "p2": p2,
        "k3": k3,
        "rms_px": rms_px,
    }
    return ModeResult(
        images={"BEFORE (distorted)": image, f"AFTER (undistorted, alpha={alpha:g})": undistorted},
        numbers=numbers,
        message=f"Undistorted {width}x{height} image with calibration RMS {rms_px:.3f} px.",
    )


def filter_mode(image, cfg, image_2=None, params=None):
    """[3.2b] Denoise an image with box, Gaussian and median spatial filters and score PSNR/MSE.

    Purpose:  Compare linear (box, Gaussian) and non-linear (median) smoothing filters (rubric 1.2, 3.2).
    Flow:     called by run_mode("filter", ...)
              -> calls filtering.add_noise [1B.1], filtering.apply_spatial_filters [1B.2],
                 filtering.compare_to_reference [1B.2m]
    Method:   optionally adds synthetic noise (default: first test in cfg.task1b.noise_tests) so PSNR/MSE
              can be measured against the clean input, then runs box, Gaussian and median filters.

    Inputs:
        image:   np.ndarray uint8 BGR or grayscale.
        cfg:     config from load_config().
        image_2: unused.
        params:  optional dict {"ksize", "sigma", "method", "noise_kind", "noise_level"}.

    Returns:
        ModeResult with noisy/box/gaussian/median images and PSNR/MSE numbers.

    Raises:
        ValueError: invalid kernel size, sigma, method, or noise settings.
    """
    params = params or {}
    settings = cfg.task1b
    ksize = int(params.get("ksize", settings.kernel_size))
    sigma = float(params.get("sigma", settings.gaussian_sigma))
    method = params.get("method", settings.filter_method)
    default_noise = settings.noise_tests[0]
    noise_kind = params.get("noise_kind", default_noise["kind"])
    noise_level = float(params.get("noise_level", default_noise["level"]))

    if noise_kind and noise_kind != "none" and noise_level > 0:
        noisy = add_noise(image, kind=noise_kind, level=noise_level, seed=cfg.seed)
        filtered = apply_spatial_filters(noisy, ksize=ksize, sigma=sigma, method=method)
        scores = compare_to_reference({"noisy": noisy, **filtered}, image)
        images = {
            f"Noisy ({noise_kind}, {noise_level:g})": noisy,
            "box": filtered["box"],
            "gaussian": filtered["gaussian"],
            "median": filtered["median"],
        }
        numbers = {f"{name}_psnr_db": round(metric["psnr_db"], 2) for name, metric in scores.items()}
        numbers.update({f"{name}_mse": round(metric["mse"], 2) for name, metric in scores.items()})
        best = max(("box", "gaussian", "median"), key=lambda n: scores[n]["psnr_db"])
        message = (f"Filtered {noise_kind} noise (k={ksize}, sigma={sigma:g}, method={method}); "
                   f"highest PSNR is {best} ({scores[best]['psnr_db']:.2f} dB).")
    else:
        filtered = apply_spatial_filters(image, ksize=ksize, sigma=sigma, method=method)
        scores = compare_to_reference(filtered, image)
        images = {"Original": image, **filtered}
        numbers = {f"{name}_psnr_db": round(metric["psnr_db"], 2) for name, metric in scores.items()}
        message = f"Applied spatial filters directly (k={ksize}, sigma={sigma:g}, method={method})."
    return ModeResult(images=images, numbers=numbers, message=message)


def frequency_mode(image, cfg, image_2=None, params=None):
    """[3.2c] Compute the 2D FFT spectrum and apply a low-pass or high-pass frequency mask.

    Purpose:  Inspect frequency content and smooth or sharpen in the Fourier domain (rubric 1.2, 3.2).
    Flow:     called by run_mode("frequency", ...)  ->  calls frequency.filter_frequency [1B.3]
    Method:   converts the input to grayscale, shifts DC to the centre, multiplies by an ideal,
              Gaussian or Butterworth mask of the chosen cut-off radius, and inverts the FFT.

    Inputs:
        image:   np.ndarray uint8 BGR or grayscale.
        cfg:     config from load_config().
        image_2: unused.
        params:  optional dict {"kind", "radius", "profile", "order"}.

    Returns:
        ModeResult with log spectrum, mask and filtered uint8 images, plus filter parameters.

    Raises:
        ValueError: invalid kind, profile, or radius.
    """
    params = params or {}
    settings = cfg.task1b
    gray = _to_gray(image)
    kind = params.get("kind", "lowpass")
    radius = float(params.get("radius", settings.fft_radius))
    profile = params.get("profile", "ideal")
    order = int(params.get("order", settings.butterworth_order))

    res = filter_frequency(gray, kind=kind, radius=radius, profile=profile, order=order)
    images = {
        "Grayscale input": gray,
        "Log |FFT| spectrum": _scale_uint8(res.log_spectrum),
        f"Mask ({profile} {kind}, r={radius:g})": _scale_uint8(res.mask),
        f"Filtered ({profile} {kind})": res.filtered_uint8,
    }
    numbers = {"kind": kind, "profile": profile, "radius_px": radius, "butterworth_order": order}
    return ModeResult(
        images=images,
        numbers=numbers,
        message=f"Frequency-domain {profile} {kind} filter with cut-off radius {radius:g} px.",
    )


def edges_mode(image, cfg, image_2=None, params=None):
    """[3.2d] Compute Sobel gradient magnitude and Canny edges on a grayscale image.

    Purpose:  Detect intensity discontinuities and edge contours (rubric 1.2, 3.2).
    Flow:     called by run_mode("edges", ...)  ->  calls edges.compute_edges [1B.4]
    Method:   Gaussian pre-smoothing followed by 3x3 Sobel gradients and Canny hysteresis thresholding
              (fixed thresholds or median-based auto thresholds).

    Inputs:
        image:   np.ndarray uint8 BGR or grayscale.
        cfg:     config from load_config().
        image_2: unused.
        params:  optional dict {"low", "high", "blur_ksize", "blur_sigma", "auto_threshold"}.

    Returns:
        ModeResult with Sobel gradient magnitude and Canny edge maps, plus thresholds and edge density.

    Raises:
        ValueError: low >= high when auto_threshold is False.
    """
    params = params or {}
    settings = cfg.task1b
    gray = _to_gray(image)
    low = int(params.get("low", settings.canny_low))
    high = int(params.get("high", settings.canny_high))
    blur_ksize = int(params.get("blur_ksize", settings.edge_blur_ksize))
    blur_sigma = float(params.get("blur_sigma", settings.edge_blur_sigma))
    auto_threshold = bool(params.get("auto_threshold", False))

    res = compute_edges(gray, low=low, high=high, blur_ksize=blur_ksize,
                        blur_sigma=blur_sigma, auto_threshold=auto_threshold)
    images = {
        "Sobel gradient magnitude": _scale_uint8(res.magnitude),
        f"Canny edges {res.thresholds}": res.canny,
    }
    numbers = {
        "canny_low": res.thresholds[0],
        "canny_high": res.thresholds[1],
        "edge_density": round(res.edge_density, 4),
        "auto_threshold": auto_threshold,
    }
    return ModeResult(
        images=images,
        numbers=numbers,
        message=f"Canny thresholds {res.thresholds}, edge density {res.edge_density:.3f}.",
    )


def features_mode(image, cfg, image_2=None, params=None):
    """[3.2e] Detect and match keypoints between two images with ratio test and optional RANSAC.

    Purpose:  Find point correspondences across two views of a scene (rubric 1.3, 3.2).
    Flow:     called by run_mode("features", ...)
              -> calls features.match_features [1B.5], visualize.draw_matches [VIS.3]
    Method:   detects ORB, SIFT or Harris keypoints, filters matches with Lowe's ratio test,
              optionally estimates a RANSAC homography, and draws matches side by side.

    Inputs:
        image:   np.ndarray uint8 BGR or grayscale (first view).
        cfg:     config from load_config().
        image_2: np.ndarray uint8 BGR or grayscale (second view, required).
        params:  optional dict {"detector", "ratio", "use_ransac", "max_features",
                 "reproj_threshold", "draw_max_matches"}.

    Returns:
        ModeResult with the side-by-side match canvas and match statistics.

    Raises:
        ValueError: image_2 is missing, unknown detector, or too few keypoints.
    """
    if image_2 is None:
        raise ValueError("[3.2e] Feature matching needs a second image.")
    params = params or {}
    settings = cfg.task1b
    detector = params.get("detector", settings.detector)
    ratio = float(params.get("ratio", settings.ratio_threshold))
    use_ransac = bool(params.get("use_ransac", settings.use_ransac))
    max_features = int(params.get("max_features", settings.max_features))
    reproj_threshold = float(params.get("reproj_threshold", settings.ransac_threshold_px))
    draw_max = int(params.get("draw_max_matches", settings.draw_max_matches))

    res = match_features(image, image_2, detector=detector, ratio=ratio, use_ransac=use_ransac,
                         max_features=max_features, reproj_threshold=reproj_threshold)
    canvas = draw_matches(image, image_2, res, max_matches=draw_max)
    numbers = dict(res.stats)
    if "inlier_ratio" in numbers:
        numbers["inlier_ratio"] = round(float(numbers["inlier_ratio"]), 3)
    inlier_note = (f", {numbers['inliers']} RANSAC inliers ({numbers['inlier_ratio']:.1%})"
                   if "inliers" in numbers else "")
    return ModeResult(
        images={f"Matches ({detector}, {res.stats['good_matches']} good{inlier_note})": canvas},
        numbers=numbers,
        message=f"{detector.upper()} found {res.stats['good_matches']} good matches{inlier_note}.",
    )


def classify_mode(image, cfg, image_2=None, params=None):
    """[3.2f] Classify an image with the trained Task 2 deep-learning model in artifacts/model.pth.

    Purpose:  Predict the flower class and top-3 softmax scores for an input image (rubric 2.3, 3.2).
    Flow:     called by run_mode("classify", ...)
              -> calls inference.load_model [3.0] (cached), inference.predict [3.3]
    Method:   loads the selected model and class metadata once from artifacts/, applies the validation
              transform, and computes softmax scores and top-3 predictions.

    Inputs:
        image:   np.ndarray uint8 BGR (H, W, 3).
        cfg:     config from load_config().
        image_2: unused.
        params:  optional dict (unused).

    Returns:
        ModeResult with the input image, predicted label/top-3 softmax scores, and calibration note.

    Raises:
        FileNotFoundError: artifacts/model.pth or artifacts/classes.json is missing.
        ValueError: image is not a 3-channel colour image.
    """
    model_path = cfg.paths.artifacts / "model.pth"
    classes_path = cfg.paths.artifacts / "classes.json"
    model, meta = _cached_model(str(model_path), str(classes_path))
    pred = predict(model, meta, image)
    numbers = {"label": pred.label, "score": round(pred.score, 4)}
    for rank, (cls_name, cls_score) in enumerate(pred.top3, start=1):
        numbers[f"top{rank}_{cls_name}"] = round(cls_score, 4)
    return ModeResult(
        images={f"Predicted: {pred.label} ({pred.score:.1%})": image},
        numbers=numbers,
        message=(f"Predicted '{pred.label}' with softmax score {pred.score:.3f} "
                 f"(note: this is a raw softmax score, not a calibrated probability)."),
    )


# [3.2] The one place that lists what the assistant can do.
MODES = {
    "undistort": undistort_mode,   # -> [1A.5]
    "filter": filter_mode,         # -> [1B.2]
    "frequency": frequency_mode,   # -> [1B.3]
    "edges": edges_mode,           # -> [1B.4]
    "features": features_mode,     # -> [1B.5], needs two images
    "classify": classify_mode,     # -> [3.3]
}


def run_mode(mode, image, cfg, image_2=None, params=None):
    """[3.1] Route a user request to the right module and return its result.

    Purpose:  Application logic: identify the requested task and run it (rubric 3.1).
    Flow:     called by app.py and the notebook  ->  MODES[mode](...)

    Inputs:
        mode:    a key of MODES.
        image:   np.ndarray uint8 BGR (H, W, 3).
        cfg:     config from load_config().
        image_2: second image, only for "features".
        params:  optional dict of UI overrides (kernel size, thresholds, ...).

    Returns:
        ModeResult.

    Raises:
        ValueError: unknown mode, or a required second image is missing.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode '{mode}'. Choose one of: {', '.join(MODES)}")
    if mode == "features" and image_2 is None:
        raise ValueError("Feature matching needs a second image.")
    return MODES[mode](image, cfg, image_2=image_2, params=params)
