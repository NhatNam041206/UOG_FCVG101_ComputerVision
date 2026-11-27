"""[2P] Task 2 - image preprocessing built from Task 1B tools (rubric 1.2, 2.1).

Flow:  ladder / classical / error_analysis call preprocess_image(bgr, recipe)
         -> [2P.1] denoise_image      (median or Gaussian, from filtering.apply_spatial_filters [1B.2])
         -> [2P.2] equalise_contrast  (CLAHE on the lightness channel)
         -> [2P.3] sharpen_image      (unsharp mask)
         -> [2P.4] crop_centre        (drop the border, where background clutter lives)
         -> [2P.5] resize_keep_aspect (short side to N px; the long side is cut to a centre square)

A recipe is a plain dict, so it lives in config.yaml and each step can be switched on or off:
    {"denoise": {"kind": "median", "ksize": 3}, "clahe": {"clip_limit": 2.0, "tile_grid": 8},
     "sharpen": {"amount": 1.0, "sigma": 1.5}, "centre_crop": {"fraction": 0.8}, "resize": {"short_side": 128}}
Steps always run in the order above, whatever the order of the keys.
"""
import cv2
import numpy as np

from src.filtering import apply_spatial_filters

STEP_ORDER = ("denoise", "clahe", "sharpen", "centre_crop", "resize")


def _check_bgr(bgr, step):
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"[{step}] expected a uint8 BGR image (H, W, 3), got {getattr(bgr, 'shape', type(bgr))}")


def denoise_image(bgr, kind="median", ksize=3, sigma=1.0):
    """[2P.1] Remove sensor / JPEG noise with a spatial filter from Task 1B.

    Purpose:  Hand-crafted features (HOG, LBP, SIFT) react to noise as if it were texture.
    Flow:     called by preprocess_image()  ->  filtering.apply_spatial_filters [1B.2]
    Method:   median keeps edges (best for salt-and-pepper style noise), Gaussian smooths everything evenly.

    Inputs:
        bgr:   uint8 (H, W, 3).
        kind:  "median", "gaussian" or "box".
        ksize: odd kernel size >= 3.
        sigma: Gaussian sigma in px.

    Returns:
        uint8 (H, W, 3), same size.

    Raises:
        ValueError: bad image or unknown kind.
    """
    _check_bgr(bgr, "2P.1")
    filtered = apply_spatial_filters(bgr, ksize=ksize, sigma=sigma)
    if kind not in filtered:
        raise ValueError(f"[2P.1] unknown filter '{kind}', use one of {sorted(filtered)}")
    return filtered[kind]


def equalise_contrast(bgr, clip_limit=2.0, tile_grid=8):
    """[2P.2] CLAHE on the L channel of Lab, so contrast improves without shifting the colours.

    Purpose:  Fix low-contrast photos (fog, backlight, flat light) that hide petal edges.
    Flow:     called by preprocess_image()
    Method:   convert to Lab, run cv2.createCLAHE on L only (tile histograms, clipped so noise is not boosted),
              convert back.

    Inputs:
        bgr:        uint8 (H, W, 3).
        clip_limit: histogram clip, higher = stronger.
        tile_grid:  number of tiles per side.

    Returns:
        uint8 (H, W, 3).
    """
    _check_bgr(bgr, "2P.2")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return cv2.cvtColor(cv2.merge([clahe.apply(lightness), a_channel, b_channel]), cv2.COLOR_LAB2BGR)


def sharpen_image(bgr, amount=1.0, sigma=1.5):
    """[2P.3] Unsharp mask: image + amount * (image - blurred image).

    Purpose:  Fix blurry or out-of-focus photos by boosting the edge band the blur removed.
    Flow:     called by preprocess_image()  ->  Gaussian from filtering.apply_spatial_filters [1B.2]

    Inputs:
        bgr:    uint8 (H, W, 3).
        amount: strength (0 = unchanged).
        sigma:  Gaussian sigma of the blur that is subtracted.

    Returns:
        uint8 (H, W, 3).
    """
    _check_bgr(bgr, "2P.3")
    ksize = max(3, int(2 * round(3 * sigma) + 1))
    blurred = apply_spatial_filters(bgr, ksize=ksize, sigma=sigma)["gaussian"]
    sharpened = bgr.astype(np.float32) + amount * (bgr.astype(np.float32) - blurred.astype(np.float32))
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def crop_centre(bgr, fraction=0.8):
    """[2P.4] Keep the central fraction of each side.

    Purpose:  Flowers are usually centred, so cutting the border removes background clutter (leaves, fences, people).
    Flow:     called by preprocess_image()

    Inputs:
        bgr:      uint8 (H, W, 3).
        fraction: share of each side kept, in (0, 1].

    Returns:
        uint8 crop.

    Raises:
        ValueError: fraction outside (0, 1].
    """
    _check_bgr(bgr, "2P.4")
    if not 0 < fraction <= 1:
        raise ValueError(f"[2P.4] fraction must be in (0, 1], got {fraction}")
    height, width = bgr.shape[:2]
    keep_h, keep_w = max(1, int(round(height * fraction))), max(1, int(round(width * fraction)))
    top, left = (height - keep_h) // 2, (width - keep_w) // 2
    return bgr[top:top + keep_h, left:left + keep_w]


def resize_keep_aspect(bgr, short_side=128, square=True):
    """[2P.5] Scale so the short side is short_side px (aspect ratio kept), then optionally centre-crop a square.

    Purpose:  Same size for every image without squashing the flower.
    Flow:     called by preprocess_image()

    Inputs:
        bgr:        uint8 (H, W, 3).
        short_side: target size in px.
        square:     True = also crop the long side to short_side.

    Returns:
        uint8 (short_side, short_side, 3) if square, else the aspect-preserved image.
    """
    _check_bgr(bgr, "2P.5")
    height, width = bgr.shape[:2]
    scale = short_side / min(height, width)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (max(short_side, round(width * scale)), max(short_side, round(height * scale))),
                         interpolation=interpolation)
    if not square:
        return resized
    top, left = (resized.shape[0] - short_side) // 2, (resized.shape[1] - short_side) // 2
    return resized[top:top + short_side, left:left + short_side]


def preprocess_image(bgr, recipe, skip=()):
    """[2P.R] Apply every step named in the recipe, in the fixed STEP_ORDER.

    Purpose:  One call that turns a raw photo into what a rung of the ladder sees.
    Flow:     called by classical.extract_classical_features, ladder (deep stage and fixes), notebook
              -> [2P.1] -> [2P.2] -> [2P.3] -> [2P.4] -> [2P.5]

    Inputs:
        bgr:    uint8 (H, W, 3).
        recipe: dict step -> parameter dict (see module docstring); empty or None = unchanged copy.
        skip:   step names to leave out (the deep stage skips "resize": its transform resizes already).

    Returns:
        uint8 BGR image.

    Raises:
        ValueError: unknown step name in the recipe.
    """
    _check_bgr(bgr, "2P.R")
    recipe = dict(recipe or {})
    unknown = set(recipe) - set(STEP_ORDER)
    if unknown:
        raise ValueError(f"[2P.R] unknown preprocessing step(s) {sorted(unknown)}, use {STEP_ORDER}")
    functions = {"denoise": denoise_image, "clahe": equalise_contrast, "sharpen": sharpen_image,
                 "centre_crop": crop_centre, "resize": resize_keep_aspect}
    image = bgr
    for step in STEP_ORDER:
        if step in recipe and step not in skip:
            image = functions[step](image, **dict(recipe[step]))
    return image
