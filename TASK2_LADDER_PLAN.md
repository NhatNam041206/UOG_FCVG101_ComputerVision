# Task 2 ladder: implementation plan

Goal: turn Task 2 from "train a CNN" into a six-rung ladder that reuses Task 1B and explains itself.
Each rung has a reason to exist, and rung 6 fixes the data after rung 5 finds what went wrong.

```
 [2P] preprocess  ->  [2C] classical  ->  [2M] ML baseline  ->  [2D] deep (GPU)  ->  [2E] errors  ->  [2F] fixes
   Task 1B tools      features + kNN       SVM / RF / LogReg      small CNN +          why wrong?       one fix per cause,
   (filter, CLAHE,    no learning          + SIFT bag of words    MobileNetV3          tag each image   retrain, compare
   resize)                                                                                                   
```

Runner: `run_ladder(cfg, smoke=False)` in `src/ladder.py`. CLI: `python -m src.ladder [--smoke] [--stages 2P 2C ...]`.
Everything is written to `results/task2_ladder/` (or `results/task2_ladder_smoke/` with `--smoke`), so the existing
`results/task2/`, `data/splits/` and `artifacts/model.pth` are never touched.

## Stages, step IDs, files

| ID | Function | File | What it does |
| --- | --- | --- | --- |
| 2P.1 | `denoise_image` | `src/preprocess.py` | median / Gaussian via `filtering.apply_spatial_filters` [1B.2] |
| 2P.2 | `equalise_contrast` | `src/preprocess.py` | CLAHE on the L channel (Lab) |
| 2P.3 | `sharpen_image` | `src/preprocess.py` | unsharp mask (Gaussian from [1B.2]) |
| 2P.4 | `crop_centre` | `src/preprocess.py` | keep the central fraction (clutter fix) |
| 2P.5 | `resize_keep_aspect` | `src/preprocess.py` | short side to N, centre square crop |
| 2P.R | `preprocess_image(bgr, recipe)` | `src/preprocess.py` | applies the recipe steps in a fixed order |
| 2C.1 | `extract_classical_features` | `src/classical.py` | HSV histogram + HOG + LBP (reuses `baselines.py`) + Canny edge density [1B.4] |
| 2C.2 | `fit_classical_baseline` | `src/classical.py` | standardise + k-NN, no training beyond storing samples |
| 2M.1 | `fit_ml_baselines` | `src/classical.py` | LogReg / SVM / random forest on the same features, tuned on validation |
| 2M.2 | `build_bovw_vocabulary`, `bovw_histogram` | `src/classical.py` | SIFT (or ORB) descriptors [1B.5a] -> k-means vocabulary -> histogram |
| 2M.3 | `fit_bovw_baseline` | `src/classical.py` | SVM on bag-of-visual-words histograms |
| 2D.1 | `train_experiment` | `src/ladder.py` | one DL experiment end to end (loaders, model, train, evaluate); GPU auto-detected |
| 2D.R | `run_deep_stage` | `src/ladder.py` | trains the experiments listed in `ladder.deep.experiments` |
| 2E.1 | `measure_image_quality` | `src/error_analysis.py` | sharpness (Laplacian variance), contrast (grey std), background clutter (border-ring Canny density), size of subject |
| 2E.2 | `tag_causes` | `src/error_analysis.py` | percentile thresholds flag blur / low contrast / clutter per image |
| 2E.3 | `rank_confusions` | `src/error_analysis.py` | most confused class pairs |
| 2E.4 | `explain_errors` | `src/error_analysis.py` | error rate with vs without each flag, lift, verdict per cause |
| 2E.R | `run_error_analysis` | `src/error_analysis.py` | runs 2E.1 to 2E.4 for the best ML and best DL model, saves tables and figures |
| 2F.1 | `build_fix_recipe` | `src/ladder.py` | recipe plus the fix's preprocessing and targeted augmentation |
| 2F.2 | `run_fix_experiment` | `src/ladder.py` | retrain one fix, score test overall and on the images flagged with its cause |
| 2F.R | `run_fixes` | `src/ladder.py` | one fix at a time, then combined; table with delta F1 and delta error rate on the flagged subset |
| 2.R-L | `run_ladder` | `src/ladder.py` | chains everything, writes `ladder_summary.csv` and `metrics.json` |

Small edits to existing files, all backwards compatible: `data_pipeline.ImageTableDataset` and `make_dataloaders`
get an optional `preprocess` callable; `make_transforms` gets optional `targeted` augmentation names
(`blur`, `low_contrast`, `clutter`); `visualize.py` gets the new figure functions (VIS.20 onward).

## Config keys (`configs/config.yaml`, new `task2_ladder` block, `paths.ladder_results`)

- `recipe`: default preprocessing for every rung (`denoise: {kind, ksize}`, `resize: {short_side}`).
- `smoke`: `per_class`, `image_size`, `epochs`, `freeze_epochs`, `vocab_size`, `max_features`.
- `classical`: `k`, `edge_low`, `edge_high`.
- `ml`: `models`, `bovw: {detector, vocab_size, max_features, image_size}`.
- `deep`: `experiments` (names from `task2.experiments`).
- `error`: `blur_percentile`, `contrast_percentile`, `clutter_percentile`, `ring_fraction`, `top_pairs`, `grid_images`.
- `fixes`: list of `{name, cause, preprocess, targeted_aug}`; `fix_model`; `combine: true`.

## Smoke test and full run

- Smoke: `python -m src.ladder --smoke` uses `per_class` images per class (8 by default), small image size, 1 epoch.
  It only proves that every stage runs; the numbers mean nothing.
- Full run on Colab A100: upload the zip, run the Colab cell, then the notebook section "2L Task 2 ladder" or
  `python -m src.ladder`. The GPU is auto-detected by `resolve_device("auto")`. The dataset downloads on the
  first run. Costs: rungs 2C/2M are CPU feature extraction (a few minutes), rung 2D reuses the Task 2 experiments,
  rung 2F retrains once per fix (about 5 fixes + 1 combined, a few minutes each on an A100).

## Honest limits

- Cause tags are heuristics from simple image statistics, not ground truth. The lift number says whether a cause
  is associated with errors, not that it proves the cause.
- Fixes can fail. The table reports every fix, including the ones that do not help.
- The Task 3 app still loads `artifacts/model.pth`. The ladder does not replace it.
