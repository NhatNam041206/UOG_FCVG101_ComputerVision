"""[2L] Task 2 ladder - the runner that chains every rung (rubric 1.2, 1.3, 2.1 to 2.3).

Flow:  run_ladder(cfg, smoke=False)
         -> [2.1]-[2.3] split the flowers dataset (same seed and rules as run_task2, but nothing in data/splits is touched)
         -> [2P] preprocess_image            recipe from config (denoise + resize), examples saved as a figure
         -> [2C] classical baseline          hand-made features + k-NN
         -> [2M] ML baselines                LogReg / SVM / random forest + SIFT bag of visual words
         -> [2D] deep learning               small CNN + MobileNetV3 transfer (GPU when available)
         -> [2E] error analysis              for the best ML and best deep model
         -> [2F] fixes                       one image-processing / augmentation fix per cause, retrained and compared
       writes results/task2_ladder/ (or task2_ladder_smoke/): ladder_summary.csv, fixes.csv, metrics.json, figures

CLI:  python -m src.ladder [--smoke]        --smoke = a handful of images per class, 1 epoch, to prove every stage runs.
Colab: the GPU is picked by [2.5d] resolve_device("auto"); see the notebook section "2L" for the full-run steps.
"""
import argparse
import functools
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.baselines import fit_baseline
from src.classical import (RungResult, build_bovw_vocabulary, build_feature_matrix, bovw_histogram,
                           extract_local_descriptors, fit_bovw_baseline, fit_classical_baseline, fit_ml_baselines)
from src.config import load_config, set_seed
from src.data_pipeline import build_manifest, clean_dataset, make_dataloaders, split_dataset
from src.error_analysis import ErrorReport, measure_quality_table, run_error_analysis
from src.evaluate import evaluate_model, predict_loader
from src.io_utils import download_and_extract, read_image, save_csv, save_json
from src.model import build_model, resolve_device
from src.preprocess import preprocess_image
from src.train import train_model

CAUSE_COLUMN = {"blur": "blurry", "low_contrast": "low_contrast", "clutter": "cluttered"}


@dataclass
class LadderReport:
    """Output of [2L.R]."""
    summary: pd.DataFrame                 # one row per model on rungs 2C, 2M, 2D
    errors: dict                          # model name -> ErrorReport
    fixes: pd.DataFrame                   # one row per fix (plus the "no fix" reference)
    out_dir: Path
    device: str
    smoke: bool
    figure_paths: list = field(default_factory=list)


def _plain(value):
    """Turn the config namespaces back into dicts / lists (recipes are plain dicts, rule R6 keeps them in YAML)."""
    if isinstance(value, SimpleNamespace):
        return {key: _plain(item) for key, item in vars(value).items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def merge_recipes(base, extra):
    """[2F.1a] Combine two preprocessing recipes; the second one adds or overrides steps.

    Inputs:
        base:  recipe dict (the ladder recipe).
        extra: recipe dict of a fix (may be empty).

    Returns:
        new recipe dict.
    """
    merged = {key: dict(value) for key, value in (base or {}).items()}
    for key, value in (extra or {}).items():
        merged[key] = dict(value)
    return merged


# ----------------------------------------------------------------------------------------------------------- data
def make_ladder_splits(cfg, smoke=False):
    """[2L.1] Build train / val / test tables with the same rules and seed as run_task2.

    Purpose:  Every rung is scored on the same split, and the Task 2 files (data/splits, artifacts) stay untouched.
    Flow:     called by run_ladder()  ->  [2.0] download if needed -> [2.1] -> [2.2] -> [2.3]
    Method:   smoke=True reads only the first `per_class` files of each class.

    Inputs:
        cfg:   config from load_config().
        smoke: use the tiny subset.

    Returns:
        (splits: dict train/val/test DataFrames with path, label; classes: sorted list of class names)
    """
    settings = cfg.task2
    raw_dir = cfg.paths.raw_dataset
    if not raw_dir.is_dir() or not any(raw_dir.iterdir()):
        download_and_extract(settings.dataset_url, raw_dir.parent)
    limit = cfg.task2_ladder.smoke.per_class if smoke else None
    manifest = build_manifest(raw_dir, limit_per_class=limit)
    clean, _ = clean_dataset(manifest, settings.min_side, settings.max_aspect, settings.dedup_distance)
    splits = split_dataset(clean, tuple(settings.split_ratios), cfg.seed)
    return splits, sorted(clean.label.unique())


def _labels(splits, classes):
    return {name: np.array([classes.index(label) for label in table.label]) for name, table in splits.items()}


# ----------------------------------------------------------------------------------------------------------- [2C][2M]
def run_classical_stages(splits, classes, ladder, recipe, smoke=False, log=lambda message: None):
    """[2L.2] Rungs 2C and 2M: features once, then k-NN, the ML classifiers and the bag of visual words.

    Flow:     called by run_ladder()   previous: [2P] recipe   next: [2D]
              -> [2C.1b] -> [2C.2] -> [2M.1] -> [2M.2a-c] -> [2M.3]

    Inputs:
        splits, classes: from [2L.1].
        ladder:          cfg.task2_ladder.
        recipe:          preprocessing recipe dict.
        smoke:           use the smoke vocabulary and feature caps.
        log:             progress callback (str).

    Returns:
        (results: list of RungResult, features: dict with the hand-crafted matrices per split and the labels).
    """
    classical, ml = ladder.classical, ladder.ml
    bovw = _plain(ml.bovw)
    if smoke:
        bovw.update(vocab_size=ladder.smoke.vocab_size, max_features=ladder.smoke.max_features)
    labels = _labels(splits, classes)
    names = ("train", "val", "test")
    sizes = [len(splits[n]) for n in names]
    cut = np.cumsum(sizes)[:-1]
    all_paths = [p for n in names for p in splits[n].path]

    log("[2C.1] extracting hand-crafted features")
    matrix = build_feature_matrix(all_paths, recipe, classical.edge_low, classical.edge_high, classical.ring_fraction,
                                  classical.n_jobs)
    x_train, x_val, x_test = np.split(matrix, cut)
    y_train, y_val, y_test = labels["train"], labels["val"], labels["test"]
    results = [fit_classical_baseline(x_train, y_train, x_val, y_val, x_test, y_test, classical.k)]          # [2C.2]
    log("[2M.1] fitting ML classifiers")
    results += fit_ml_baselines(x_train, y_train, x_val, y_val, x_test, y_test, tuple(ml.models))            # [2M.1]

    log(f"[2M.2] {bovw['detector']} bag of visual words")
    descriptors = extract_local_descriptors(all_paths, recipe, bovw["detector"], bovw["max_features"],
                                            bovw["image_size"], classical.n_jobs)
    d_train = descriptors[:sizes[0]]
    vocabulary = build_bovw_vocabulary(d_train, bovw["vocab_size"])
    hist = np.stack([bovw_histogram(d, vocabulary) for d in descriptors])
    h_train, h_val, h_test = np.split(hist, cut)
    results.append(fit_bovw_baseline(h_train, y_train, h_val, y_val, h_test, y_test, bovw["detector"]))       # [2M.3]
    return results, {"x": (x_train, x_val, x_test), "y": (y_train, y_val, y_test)}


# ----------------------------------------------------------------------------------------------------------- [2D]
def train_experiment(experiment, splits, classes, settings, device, seed, recipe=None, targeted=(), smoke=None):
    """[2D.1] Train and score one deep experiment end to end.

    Purpose:  One function used by the deep rung and by every fix, so they differ only in what is passed in.
    Flow:     called by run_deep_stage(), run_fixes()
              -> [2.4] make_dataloaders -> [2.5] build_model -> [2.6] train_model -> [2.7] evaluate_model
    Method:   `recipe` is applied to every split before the transform (its resize step is skipped: the transform
              resizes). `targeted` augmentations apply to the train split only. `smoke` overrides image size,
              batch size and epochs.

    Inputs:
        experiment: dict from task2.experiments (model_name, image_size, augment, epochs, learning_rate, ...).
        splits, classes: from [2L.1].
        settings:   cfg.task2 (batch_size, weight_decay, label_smoothing, num_workers).
        device:     "cpu" or "cuda".
        seed:       random seed for this run.
        recipe:     preprocessing recipe dict or None.
        targeted:   targeted augmentation names.
        smoke:      cfg.task2_ladder.smoke namespace or None.

    Returns:
        RungResult (rung "2D deep") with test predictions; `model` holds the trained network.
    """
    exp = dict(experiment)
    batch_size = settings.batch_size
    if smoke is not None:
        exp.update(image_size=smoke.image_size, epochs=smoke.epochs, freeze_epochs=smoke.freeze_epochs)
        batch_size = smoke.batch_size
    set_seed(seed)
    torch.manual_seed(seed)
    preprocess = functools.partial(preprocess_image, recipe=recipe, skip=("resize",)) if recipe else None
    loaders = make_dataloaders(splits, classes, exp["image_size"], batch_size, seed, augment=exp["augment"],
                               num_workers=settings.num_workers, preprocess=preprocess, targeted=tuple(targeted))
    model = build_model(exp["model_name"], len(classes))
    started = time.perf_counter()
    model, _ = train_model(model, loaders, exp["epochs"], exp["learning_rate"], settings.weight_decay, device=device,
                           freeze_epochs=exp.get("freeze_epochs", 0), fine_tune_lr=exp.get("fine_tune_lr"),
                           label_smoothing=settings.label_smoothing)
    seconds = time.perf_counter() - started
    val_result = evaluate_model(model, loaders["val"], classes, device)
    _, predicted, _, _ = predict_loader(model, loaders["test"], device)
    test_result = evaluate_model(model, loaders["test"], classes, device)
    return RungResult(rung="2D deep", name=exp["name"], features=f"{exp['model_name']} on {device}", params={"seed": seed},
                      val_macro_f1=val_result.macro_f1, test_accuracy=test_result.accuracy,
                      test_macro_f1=test_result.macro_f1, fit_seconds=round(seconds, 1), test_predicted=predicted,
                      model=model)


def _experiment(cfg, name):
    for experiment in cfg.task2.experiments:
        if experiment["name"] == name:
            return experiment
    raise ValueError(f"[2L] experiment '{name}' not in task2.experiments ({[e['name'] for e in cfg.task2.experiments]})")


def run_deep_stage(cfg, splits, classes, recipe, device, smoke=False, log=lambda message: None):
    """[2D.R] Train every experiment listed in task2_ladder.deep.experiments.

    Flow:     called by run_ladder()   previous: [2M]   next: [2E]  ->  [2D.1] per experiment

    Inputs:
        cfg, splits, classes: as usual.
        recipe: preprocessing recipe dict applied before the deep transform.
        device: "cpu" or "cuda".
        smoke:  use the smoke overrides.
        log:    progress callback.

    Returns:
        list of RungResult.
    """
    results = []
    for name in cfg.task2_ladder.deep.experiments:
        log(f"[2D.1] training {name} on {device}")
        results.append(train_experiment(_experiment(cfg, name), splits, classes, cfg.task2, device, cfg.seed, recipe,
                                        smoke=cfg.task2_ladder.smoke if smoke else None))
    return results


# ----------------------------------------------------------------------------------------------------------- [2F]
def build_fix_recipe(base_recipe, fix):
    """[2F.1] Recipe and augmentation list for one fix, on top of the ladder recipe.

    Inputs:
        base_recipe: ladder recipe dict.
        fix:         dict with name, cause and optional preprocess / targeted_aug.

    Returns:
        (recipe dict, targeted augmentation tuple).
    """
    return merge_recipes(base_recipe, fix.get("preprocess")), tuple(fix.get("targeted_aug", ()))


def _flagged_error_rate(predicted, y_true, flags, cause):
    """Percent of mistakes among the images carrying the cause flag (cause 'any' = flagged by at least one)."""
    mask = flags.any(axis=1).to_numpy() if cause == "any" else flags[CAUSE_COLUMN[cause]].to_numpy()
    return float(100 * (predicted[mask] != y_true[mask]).mean()) if mask.any() else float("nan")


def run_fix_experiment(cfg, splits, classes, y_test, flags, fix, base_recipe, device, smoke=False):
    """[2F.2] Retrain one fix (all seeds) and score it overall and on the images flagged with its cause.

    Purpose:  Turn "we think blur hurts" into a measured before / after.
    Flow:     called by run_fixes()  ->  [2F.1] build_fix_recipe -> [2D.1] train_experiment per seed

    Inputs:
        cfg, splits, classes: as usual.
        y_test:     integer test labels.
        flags:      DataFrame of cause flags for the test images from [2E.2] (same order as splits["test"]).
        fix:        dict name, cause, preprocess, targeted_aug ({"name": "no fix", "cause": "any"} = reference).
        base_recipe: ladder recipe dict.
        device:     "cpu" or "cuda".
        smoke:      use the smoke overrides.

    Returns:
        dict: fix, cause, macro_f1 (mean over seeds), macro_f1_std, flagged_error_rate (mean, percent, on the images
        flagged with the fix's cause), seeds, rates (the same rate for every cause subset).
    """
    ladder_fix = cfg.task2_ladder.fixes
    seeds = list(cfg.task2_ladder.smoke.seeds) if smoke else list(ladder_fix.seeds)
    recipe, targeted = build_fix_recipe(base_recipe, fix)
    experiment = _experiment(cfg, ladder_fix.model)
    if targeted:
        experiment = {**experiment, "augment": True}
    scores, rates = [], {cause: [] for cause in (*CAUSE_COLUMN, "any")}
    for seed in seeds:
        result = train_experiment(experiment, splits, classes, cfg.task2, device, seed, recipe, targeted,
                                  cfg.task2_ladder.smoke if smoke else None)
        scores.append(result.test_macro_f1)
        for cause in rates:
            rates[cause].append(_flagged_error_rate(result.test_predicted, y_test, flags, cause))
    mean_rates = {cause: float(np.nanmean(values)) for cause, values in rates.items()}
    return {"fix": fix["name"], "cause": fix["cause"], "macro_f1": float(np.mean(scores)),
            "macro_f1_std": float(np.std(scores)), "flagged_error_rate": mean_rates[fix["cause"]],
            "seeds": len(seeds), "rates": mean_rates}


def _verdict(delta, tolerance):
    if delta > tolerance:
        return "helped"
    if delta < -tolerance:
        return "hurt"
    return "no clear effect"


def run_fixes(cfg, splits, classes, y_test, flags, base_recipe, device, classical_features=None, smoke=False,
              log=lambda message: None):
    """[2F.R] Try each fix alone, then all together, and compare with the same model trained without any fix.

    Purpose:  Fix the data, not just the parameters: each fix targets one cause found in [2E].
    Flow:     called by run_ladder()   previous: [2E]  ->  [2F.2] per fix (+ reference + combined)
    Method:   the reference ("no fix") is retrained with the same seeds, so differences come from the fix. A fix
              "helped" only if the mean macro F1 gain exceeds max(0.01, seed-to-seed std of the reference); the table
              keeps the ones that did not help. With ml_fixes the classical SVM is re-scored with each preprocessing fix
              (CPU only).

    Inputs:
        cfg, splits, classes: as usual.
        y_test:     integer test labels.
        flags:      cause flags of the test images ([2E.2] of the deep model's analysis).
        base_recipe: ladder recipe dict.
        device:     "cpu" or "cuda".
        classical_features: dict from run_classical_stages (for the SVM re-score) or None.
        smoke:      use the smoke overrides.
        log:        progress callback.

    Returns:
        DataFrame: fix, cause, macro_f1, delta_macro_f1, flagged_error_rate, delta_flagged_error_rate, verdict,
        svm_macro_f1, svm_delta_macro_f1 (when ml_fixes), seeds.
    """
    fixes = _plain(cfg.task2_ladder.fixes.list)
    if cfg.task2_ladder.fixes.combine and len(fixes) > 1:
        combined = {"name": "combined", "cause": "any", "preprocess": {}, "targeted_aug": []}
        for fix in fixes:
            combined["preprocess"].update(fix.get("preprocess", {}))
            combined["targeted_aug"] += [a for a in fix.get("targeted_aug", []) if a not in combined["targeted_aug"]]
        fixes.append(combined)
    log("[2F.2] reference (no fix)")
    reference = run_fix_experiment(cfg, splits, classes, y_test, flags, {"name": "no fix", "cause": "any"}, base_recipe,
                                   device, smoke)
    tolerance = max(0.01, reference["macro_f1_std"])
    rows = [dict(reference, verdict="reference", delta_macro_f1=0.0, delta_flagged_error_rate=0.0)]
    svm_reference = None
    if cfg.task2_ladder.fixes.ml_fixes and classical_features is not None:
        svm_reference = _svm_macro_f1(cfg, splits, classes, base_recipe, None)
        rows[0]["svm_macro_f1"], rows[0]["svm_delta_macro_f1"] = svm_reference, 0.0
    for fix in fixes:
        log(f"[2F.2] fix: {fix['name']} (cause: {fix['cause']})")
        row = run_fix_experiment(cfg, splits, classes, y_test, flags, fix, base_recipe, device, smoke)
        row["delta_macro_f1"] = row["macro_f1"] - reference["macro_f1"]
        row["delta_flagged_error_rate"] = row["flagged_error_rate"] - reference["rates"][fix["cause"]]
        row["verdict"] = _verdict(row["delta_macro_f1"], tolerance)
        rows.append(row)
        if svm_reference is not None and fix.get("preprocess"):
            row["svm_macro_f1"] = _svm_macro_f1(cfg, splits, classes, base_recipe, fix)
            row["svm_delta_macro_f1"] = row["svm_macro_f1"] - svm_reference
    return pd.DataFrame(rows).drop(columns=["rates"])


def _svm_macro_f1(cfg, splits, classes, base_recipe, fix):
    """Test macro F1 of the classical SVM with the ladder recipe, plus the fix's preprocessing when given."""
    recipe = merge_recipes(base_recipe, fix.get("preprocess") if fix else None)
    c = cfg.task2_ladder.classical
    names = ("train", "val", "test")
    cut = np.cumsum([len(splits[n]) for n in names])[:-1]
    matrix = build_feature_matrix([p for n in names for p in splits[n].path], recipe, c.edge_low, c.edge_high,
                                  c.ring_fraction, c.n_jobs)
    labels = _labels(splits, classes)
    x_train, x_val, x_test = np.split(matrix, cut)
    return fit_baseline("SVM (RBF kernel)", "fix", x_train, labels["train"], x_val, labels["val"], x_test,
                        labels["test"]).test_macro_f1


# ----------------------------------------------------------------------------------------------------------- [2L.R]
def run_ladder(cfg, smoke=False, log=lambda message: None):
    """[2L.R] Run the whole ladder and save tables, figures and metrics.

    Purpose:  One call from raw photos to "what each rung scores, what went wrong, and which fixes helped".
    Flow:     called by notebook / CLI  ->  [2L.1] -> [2P] -> [2L.2] -> [2D.R] -> [2E.R] x2 -> [2F.R]
              writes <results>/task2_ladder[_smoke]/ only: data/splits, artifacts and results/task2 are not touched.

    Inputs:
        cfg:   config from load_config().
        smoke: tiny subset and 1 epoch (proves every stage runs; the numbers mean nothing).
        log:   progress callback taking a str (the CLI passes print).

    Returns:
        LadderReport.
    """
    import matplotlib.pyplot as plt

    from src.visualize import plot_fix_results, plot_ladder_scores, show_preprocessing

    ladder = cfg.task2_ladder
    out_dir = cfg.paths.results / (ladder.smoke.out_dir if smoke else ladder.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = resolve_device(getattr(cfg.task2, "device", "auto"))
    log(f"[2L.R] device: {device}; smoke: {smoke}")
    recipe = _plain(ladder.recipe)
    splits, classes = make_ladder_splits(cfg, smoke)
    log(f"[2L.1] images per split: { {n: len(t) for n, t in splits.items()} }, classes: {classes}")
    figure_paths = []

    # [2P] before / after examples
    examples = [read_image(splits["train"][splits["train"].label == c].path.iloc[0], max_side=320) for c in classes]
    steps = [("denoise (median 3)", lambda im: preprocess_image(im, {"denoise": recipe.get("denoise", {})})),
             ("CLAHE", lambda im: preprocess_image(im, {"clahe": {"clip_limit": 2.0, "tile_grid": 8}})),
             ("sharpen", lambda im: preprocess_image(im, {"sharpen": {"amount": 1.0, "sigma": 1.5}})),
             ("centre crop 80 %", lambda im: preprocess_image(im, {"centre_crop": {"fraction": 0.8}}))]
    figure = show_preprocessing(examples, steps, classes)
    figure.savefig(out_dir / "01_preprocessing.png", dpi=80, bbox_inches="tight")
    plt.close(figure)
    figure_paths.append(out_dir / "01_preprocessing.png")

    classical_results, features = run_classical_stages(splits, classes, ladder, recipe, smoke, log)
    deep_results = run_deep_stage(cfg, splits, classes, recipe, device, smoke, log)
    results = classical_results + deep_results
    summary = pd.DataFrame([{"rung": r.rung, "name": r.name, "features": r.features, "chosen_params": str(r.params),
                             "val_macro_f1": round(r.val_macro_f1, 4), "test_accuracy": round(r.test_accuracy, 4),
                             "test_macro_f1": round(r.test_macro_f1, 4), "fit_seconds": r.fit_seconds}
                            for r in results])
    save_csv(summary.to_dict("records"), out_dir / "ladder_summary.csv")
    figure = plot_ladder_scores(summary)
    figure.savefig(out_dir / "02_ladder.png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    figure_paths.append(out_dir / "02_ladder.png")

    # [2E] errors of the best classical/ML model and the best deep model (chosen on validation, like Task 2)
    best = {rung: max((r for r in results if r.rung == rung), key=lambda r: r.val_macro_f1)
            for rung in ("2M machine learning", "2D deep")}
    test_paths = list(splits["test"].path)
    y_test = _labels(splits, classes)["test"]
    log("[2E.1] measuring image quality of the test photos")
    quality = measure_quality_table(test_paths, ring_fraction=ladder.error.ring_fraction, edge_low=ladder.error.edge_low,
                                    edge_high=ladder.error.edge_high, n_jobs=ladder.classical.n_jobs)
    errors = {}
    for rung, result in best.items():
        errors[result.name] = run_error_analysis(result.name, test_paths, y_test, result.test_predicted, classes,
                                                 ladder.error, quality, out_dir)
    for slug_path in sorted(out_dir.glob("errors_*.png")):
        figure_paths.append(slug_path)

    # [2F] fixes, flags come from the deep model's analysis (same flags for every fix, so rates are comparable)
    deep_name = best["2D deep"].name
    flags = errors[deep_name].table[["blurry", "low_contrast", "cluttered"]]
    fixes = run_fixes(cfg, splits, classes, y_test, flags, recipe, device, features, smoke, log)
    save_csv(fixes.round(4).to_dict("records"), out_dir / "fixes.csv")
    figure = plot_fix_results(fixes[fixes.verdict != "reference"])
    figure.savefig(out_dir / "03_fixes.png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    figure_paths.append(out_dir / "03_fixes.png")

    save_json({"smoke": smoke, "device": device, "classes": classes,
               "images": {n: len(t) for n, t in splits.items()}, "recipe": recipe,
               "summary": summary.to_dict("records"),
               "error_findings": {name: report.findings for name, report in errors.items()},
               "fixes": fixes.round(4).to_dict("records"),
               "note": "cause flags are heuristics; deltas smaller than max(0.01, reference seed std) are 'no clear effect'"},
              out_dir / "metrics.json")
    return LadderReport(summary=summary, errors=errors, fixes=fixes, out_dir=out_dir, device=device, smoke=smoke,
                        figure_paths=figure_paths)


def main(argv=None):
    """CLI entry: python -m src.ladder [--smoke] [--config path]."""
    parser = argparse.ArgumentParser(description="Task 2 ladder: preprocessing -> classical -> ML -> deep -> errors -> fixes")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch: proves every stage runs")
    parser.add_argument("--config", default=None, help="path to a config.yaml (default: configs/config.yaml)")
    arguments = parser.parse_args(argv)
    cfg = load_config(arguments.config) if arguments.config else load_config()
    report = run_ladder(cfg, smoke=arguments.smoke, log=print)
    print(report.summary.to_string(index=False))
    print(report.fixes.round(3).to_string(index=False))
    print(f"results in {report.out_dir}")


if __name__ == "__main__":
    main()
