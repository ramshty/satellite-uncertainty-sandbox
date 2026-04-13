# Satellite Patch Uncertainty Sandbox

This project explores confidence-aware image classification on `60 x 60` RGB satellite patches. The model predicts one of six numeric class IDs (`0` to `5`) and can abstain with `-1` when confidence is too low, which makes it a compact sandbox for calibration, abstention, and uncertainty analysis rather than plain top-1 classification.

The folder keeps the original baseline assets, but the local workflow here is organized like a small side project: reproducible CLI entry points, generated reports, validation plots, and comparison artifacts you can reuse in a portfolio or project write-up.

## What it does

- loads the provided train, validation, and test splits
- evaluates the pretrained MAP checkpoint on the validation set
- calibrates an abstention threshold instead of forcing a prediction on every patch
- exports plots for reliability, threshold trade-offs, confidence extremes, and per-class accuracy
- supports side-by-side comparisons between MAP and SWAG-based inference modes

Two limits are important:

- the source files do not include semantic class names, so labels stay numeric instead of inventing meanings
- the validation split contains `20` ambiguous examples labeled `-1`, and the cost metric explicitly rewards abstaining on hard cases

## Quick Start

```bash
pip install -r requirements.txt
python side_project.py summarize-data
python side_project.py preview-data --output outputs/dataset_preview.png
python side_project.py evaluate --mode map --output-dir outputs/evaluation_map
python side_project.py compare-modes --modes map swag-full --output-dir outputs/comparison
```

If Matplotlib complains about cache directories in a restricted environment, set:

```bash
export MPLCONFIGDIR=/tmp/matplotlib
```

## Dataset Snapshot

- train split: `1,800` images, evenly balanced across classes `0` to `5`
- validation split: `140` images total, with `20` ambiguous samples and `20` examples for each known class
- test split: `7,839` unlabeled images
- image shape: `3 x 60 x 60`
- metadata available: `is_snow`, `is_cloud`

The current model uses the imagery only; snow and cloud indicators are reported for analysis but are not used as direct inputs.

![Dataset preview](assets/readme/dataset_preview.png)

## Latest Local Results

Latest verified MAP run on April 13, 2026:

```bash
python side_project.py evaluate --mode map --output-dir outputs/evaluation_map
```

- overall validation accuracy: `0.779`
- known-class validation accuracy: `0.833`
- ambiguous-sample abstention rate: `0.450`
- validation cost: `0.514`
- best observed validation cost on the threshold sweep: `0.500`
- expected calibration error: `0.192`

Generated evaluation assets:

- `outputs/evaluation_map/report.json`
- `outputs/evaluation_map/reliability_diagram.png`
- `outputs/evaluation_map/threshold_cost_curve.png`
- `outputs/evaluation_map/class_accuracy.png`
- `outputs/evaluation_map/confidence_extremes.png`

![Reliability diagram](assets/readme/reliability_diagram.png)
![Threshold vs cost](assets/readme/threshold_cost_curve.png)
![Per-class accuracy](assets/readme/class_accuracy.png)

## Comparison Workflow

Use the comparison command to benchmark multiple inference modes and generate a single summary image:

```bash
python side_project.py compare-modes --modes map swag-full --output-dir outputs/comparison
```

This writes one report directory per mode, plus:

- `outputs/comparison/comparison_summary.json`
- `outputs/comparison/mode_comparison.png`

Current comparison artifact in `outputs/comparison/` combines the refreshed April 13, 2026 MAP report with the stored SWAG-full report already present in `outputs/evaluation/report.json`. Re-run `compare-modes` to refresh both branches from scratch.

The MAP path is currently the strongest default in this repo because it reaches lower validation cost than the existing SWAG configuration while staying much faster to run locally.

![Mode comparison](assets/readme/mode_comparison.png)

## Project Layout

- `side_project.py`: CLI for summaries, previews, evaluation, comparison, and test prediction export
- `solution.py`: uncertainty-aware inference implementation, including MAP and SWAG modes
- `util.py`: calibration, cost, plotting, and reproducibility helpers
- `outputs/`: generated reports and plots
- `checker_client.py`, `runner.sh`, `Dockerfile`: original baseline tooling kept for reference

## Provenance

This folder is built on top of provided dataset files, metadata, and baseline checkpoint weights:

- `train_xs.npz`, `val_xs.npz`, `test_xs.npz`
- `train_ys.npz`, `val_ys.npz`
- `map_weights.pt`

The side-project framing, local CLI, generated assets, and README improvements are the original additions in this version. Original checker-oriented files are kept in the repo, but the recommended entry point for normal use is `side_project.py`.
