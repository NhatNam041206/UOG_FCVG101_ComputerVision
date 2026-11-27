"""[2E] Task 2 - error analysis: what went wrong, and why (rubric 2.3).

Flow:  ladder.run_ladder(cfg)  ->  run_error_analysis(...) once per model (best ML rung, best deep rung)
         -> [2E.1] measure_image_quality   sharpness, contrast, background clutter of the RAW photo
         -> [2E.2] tag_causes              flag the blurry / low-contrast / cluttered images (percentile thresholds)
         -> [2E.3] rank_confusions         which class pairs get mixed up
         -> [2E.4] explain_errors          error rate with vs without each flag: is the cause linked to the mistakes?
       writes results/task2_ladder/error_<model>.csv, errors_<model>_pairs.csv, errors_<model>_causes.csv + figures

The cause tags are heuristics from simple image statistics. A high lift says "this kind of image is mistaken more
often", which points the fixes in rung [2F] at the right images; it does not prove that the cause is the reason.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import fisher_exact

from src.edges import compute_edges
from src.io_utils import read_image

CAUSES = {"blurry": "blur", "low_contrast": "low contrast", "cluttered": "background clutter"}


@dataclass
class ErrorReport:
    """Output of [2E.R] for one model."""
    model: str
    table: pd.DataFrame            # one row per test image: path, true, predicted, wrong, quality numbers, flags
    pairs: pd.DataFrame            # confused class pairs
    causes: pd.DataFrame           # per-cause error rates, lift, verdict
    findings: list = field(default_factory=list)       # plain-language sentences for the report


# ----------------------------------------------------------------------------------------------------------- [2E.1]
def measure_image_quality(bgr, side=128, ring_fraction=0.25, edge_low=80, edge_high=160):
    """[2E.1] Three numbers that describe how hard a photo is.

    Purpose:  Turn "this looks blurry / flat / messy" into measurements, so mistakes can be grouped by cause.
    Flow:     called by measure_quality_table()  ->  [1B.4] compute_edges
    Method:   short side scaled to `side`, centre square, then
              sharpness = variance of the Laplacian of the grey image (low = blurry);
              contrast  = 5th to 95th percentile range of the grey levels (low = flat or washed out);
              clutter   = Canny edge density in the border ring (high = busy background around the flower).

    Inputs:
        bgr:           uint8 (H, W, 3), the RAW photo (before any fix).
        side:          working size in px, so numbers are comparable across photo sizes.
        ring_fraction: border ring width as a share of the side.
        edge_low/high: Canny thresholds.

    Returns:
        dict sharpness, contrast, clutter (floats).
    """
    height, width = bgr.shape[:2]
    scale = side / min(height, width)
    resized = cv2.resize(bgr, (max(side, round(width * scale)), max(side, round(height * scale))),
                         interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - side) // 2, (resized.shape[1] - side) // 2
    gray = cv2.cvtColor(resized[top:top + side, left:left + side], cv2.COLOR_BGR2GRAY)
    canny = compute_edges(gray, low=edge_low, high=edge_high).canny > 0
    margin = int(round(side * ring_fraction))
    inner = canny[margin:side - margin, margin:side - margin]
    ring = (canny.sum() - inner.sum()) / max(canny.size - inner.size, 1)
    low, high = np.percentile(gray, [5, 95])
    return {"sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "contrast": float(high - low),
            "clutter": float(ring)}


def _quality_job(path, side, ring_fraction, edge_low, edge_high):
    return measure_image_quality(read_image(path), side, ring_fraction, edge_low, edge_high)


def measure_quality_table(paths, side=128, ring_fraction=0.25, edge_low=80, edge_high=160, n_jobs=-1):
    """[2E.1b] [2E.1] for many images in parallel.

    Inputs:
        paths: image paths.
        side, ring_fraction, edge_low, edge_high: as in [2E.1].
        n_jobs: processes.

    Returns:
        DataFrame (N, 3) with columns sharpness, contrast, clutter, in the order of paths.
    """
    rows = Parallel(n_jobs=n_jobs)(delayed(_quality_job)(p, side, ring_fraction, edge_low, edge_high) for p in paths)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------- [2E.2]
def tag_causes(quality, blur_percentile=25, contrast_percentile=25, clutter_percentile=75):
    """[2E.2] Flag the images that fall in the worst part of each quality distribution.

    Flow:     called by run_error_analysis()   previous: [2E.1]   next: [2E.4]
    Method:   blurry = sharpness at or below its blur_percentile; low_contrast = contrast at or below its
              contrast_percentile; cluttered = clutter at or above its clutter_percentile. The percentile cut is taken
              over the images being analysed, so each flag marks the worst quarter (by default).

    Inputs:
        quality: DataFrame with sharpness, contrast, clutter.
        *_percentile: 0-100 cut points.

    Returns:
        DataFrame of bool columns blurry, low_contrast, cluttered (same index).

    Raises:
        ValueError: missing columns.
    """
    missing = {"sharpness", "contrast", "clutter"} - set(quality.columns)
    if missing:
        raise ValueError(f"[2E.2] quality table lacks {sorted(missing)}")
    return pd.DataFrame({
        "blurry": quality.sharpness <= np.percentile(quality.sharpness, blur_percentile),
        "low_contrast": quality.contrast <= np.percentile(quality.contrast, contrast_percentile),
        "cluttered": quality.clutter >= np.percentile(quality.clutter, clutter_percentile)}, index=quality.index)


# ----------------------------------------------------------------------------------------------------------- [2E.3]
def rank_confusions(y_true, y_pred, classes, top=5):
    """[2E.3] The class pairs the model mixes up most, both directions added.

    Flow:     called by run_error_analysis()

    Inputs:
        y_true, y_pred: integer labels.
        classes:        class names.
        top:            number of pairs returned.

    Returns:
        DataFrame pair, a_as_b, b_as_a, errors, share_of_errors (sorted by errors, largest first).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total_errors = max(int((y_true != y_pred).sum()), 1)
    rows = []
    for a in range(len(classes)):
        for b in range(a + 1, len(classes)):
            a_as_b = int(((y_true == a) & (y_pred == b)).sum())
            b_as_a = int(((y_true == b) & (y_pred == a)).sum())
            if a_as_b + b_as_a:
                rows.append({"pair": f"{classes[a]} / {classes[b]}", "a_as_b": a_as_b, "b_as_a": b_as_a,
                             "errors": a_as_b + b_as_a, "share_of_errors": round((a_as_b + b_as_a) / total_errors, 3)})
    frame = pd.DataFrame(rows, columns=["pair", "a_as_b", "b_as_a", "errors", "share_of_errors"])
    return frame.sort_values("errors", ascending=False).head(top).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------- [2E.4]
def explain_errors(wrong, flags, lift_threshold=1.25, min_errors=3):
    """[2E.4] Compare the error rate of flagged images with the rest, for each cause.

    Purpose:  Decide which causes are worth fixing: a cause is "linked" when flagged images are mistaken clearly more
              often and the difference is not just chance.
    Flow:     called by run_error_analysis()   previous: [2E.3]   next: [2F] fixes
    Method:   lift = error rate of flagged / error rate of the others; Fisher's exact test on the 2 x 2 table gives p.
              Verdict "linked" needs lift >= lift_threshold, at least min_errors errors among the flagged images
              and p < 0.10 (small test sets are noisy, so the bar is stated, not hidden).

    Inputs:
        wrong:          bool array, True where the model was wrong.
        flags:          DataFrame of bool cause columns from [2E.2].
        lift_threshold: minimum lift for "linked".
        min_errors:     minimum errors inside the flagged group.

    Returns:
        DataFrame cause, flagged, error_rate_flagged, error_rate_other, lift, p_value, verdict.
    """
    wrong = np.asarray(wrong, bool)
    rows = []
    for column, label in CAUSES.items():
        flagged = flags[column].to_numpy()
        wrong_in, n_in = int(wrong[flagged].sum()), int(flagged.sum())
        wrong_out, n_out = int(wrong[~flagged].sum()), int((~flagged).sum())
        rate_in = wrong_in / max(n_in, 1)
        rate_out = wrong_out / max(n_out, 1)
        lift = rate_in / rate_out if rate_out > 0 else (np.inf if rate_in > 0 else 1.0)
        p_value = fisher_exact([[wrong_in, n_in - wrong_in], [wrong_out, n_out - wrong_out]])[1] if n_in and n_out else 1.0
        linked = lift >= lift_threshold and wrong_in >= min_errors and p_value < 0.10
        rows.append({"cause": label, "column": column, "flagged": n_in, "errors_flagged": wrong_in,
                     "error_rate_flagged": round(rate_in, 4), "error_rate_other": round(rate_out, 4),
                     "lift": round(float(lift), 2) if np.isfinite(lift) else float("inf"),
                     "p_value": round(float(p_value), 4), "verdict": "linked" if linked else "no clear link"})
    return pd.DataFrame(rows)


def _findings(model, pairs, causes, error_count, total):
    lines = [f"{model}: {error_count} of {total} test images wrong ({100 * error_count / max(total, 1):.1f} %)."]
    if len(pairs):
        top = pairs.iloc[0]
        lines.append(f"Most confused pair: {top.pair} ({top.errors} errors, {100 * top.share_of_errors:.0f} % of all errors).")
    for _, row in causes.iterrows():
        lines.append(f"{row.cause}: error rate {100 * row.error_rate_flagged:.1f} % when flagged vs "
                     f"{100 * row.error_rate_other:.1f} % otherwise (lift {row.lift}, p = {row.p_value}) -> {row.verdict}.")
    return lines


# ----------------------------------------------------------------------------------------------------------- [2E.R]
def run_error_analysis(model_name, paths, y_true, y_pred, classes, settings, quality=None, out_dir=None):
    """[2E.R] Run [2E.1] to [2E.4] for one model's test predictions and save tables and figures.

    Purpose:  Say what went wrong and which images are to blame before any fix is tried.
    Flow:     called by ladder.run_ladder()  ->  [2E.1] -> [2E.2] -> [2E.3] -> [2E.4]; figures from visualize VIS.20-22
    Method:   quality numbers are measured once per image set (pass `quality` to share them between models).

    Inputs:
        model_name: label used in file names and titles.
        paths:      test image paths.
        y_true:     integer labels.
        y_pred:     integer predictions of this model.
        classes:    class names.
        settings:   cfg.task2_ladder.error (percentiles, ring_fraction, top_pairs, grid_images, lift_threshold,
                    min_errors, edge_low, edge_high).
        quality:    optional DataFrame from [2E.1b] for the same paths.
        out_dir:    folder for CSVs and figures (None = nothing saved).

    Returns:
        ErrorReport.

    Raises:
        ValueError: lengths of paths, y_true and y_pred differ.
    """
    from src.io_utils import save_csv
    from src.visualize import plot_cause_rates, plot_confusion_pairs, show_error_gallery

    if not len(paths) == len(y_true) == len(y_pred):
        raise ValueError(f"[2E.R] paths ({len(paths)}), y_true ({len(y_true)}) and y_pred ({len(y_pred)}) differ in length")
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if quality is None:
        quality = measure_quality_table(paths, ring_fraction=settings.ring_fraction, edge_low=settings.edge_low,
                                        edge_high=settings.edge_high)
    flags = tag_causes(quality, settings.blur_percentile, settings.contrast_percentile, settings.clutter_percentile)
    wrong = y_true != y_pred
    table = pd.concat([pd.DataFrame({"path": [str(p) for p in paths], "true": [classes[i] for i in y_true],
                                     "predicted": [classes[i] for i in y_pred], "wrong": wrong}), quality, flags], axis=1)
    pairs = rank_confusions(y_true, y_pred, classes, settings.top_pairs)
    causes = explain_errors(wrong, flags, settings.lift_threshold, settings.min_errors)
    report = ErrorReport(model=model_name, table=table, pairs=pairs, causes=causes,
                         findings=_findings(model_name, pairs, causes, int(wrong.sum()), len(wrong)))
    if out_dir is not None:
        import matplotlib.pyplot as plt
        slug = "".join(c if c.isalnum() else "_" for c in model_name).strip("_")
        save_csv(table.to_dict("records"), out_dir / f"error_{slug}.csv")
        save_csv(pairs.to_dict("records") or [{"pair": "no errors"}], out_dir / f"errors_{slug}_pairs.csv")
        save_csv(causes.to_dict("records"), out_dir / f"errors_{slug}_causes.csv")
        for name, figure in ((f"errors_{slug}_pairs.png", plot_confusion_pairs(pairs, model_name)),
                             (f"errors_{slug}_causes.png", plot_cause_rates(causes, model_name)),
                             (f"errors_{slug}_gallery.png", show_error_gallery(table, settings.grid_images, model_name))):
            figure.savefig(out_dir / name, dpi=110, bbox_inches="tight")
            plt.close(figure)
    return report
