# Bearing Fault Detection

This repository contains CWRU bearing-fault preprocessing, KAT(based on [Kolmogorov-Arnold Transformer](https://github.com/Adamdad/kat))/ResNet models, and experiment runners. The current FMD-CWT shared-encoder results and their interpretation are documented in [the model technical plan](docs/model-technical-plan.md), section 5.5.

## Project structure

| Path | Contents and purpose |
|---|---|
| `data/cwru/` | Current CWRU raw-MAT loader, temporal splitting/windowing, preprocessing (raw-STFT, CWT, FMD, Python ICEEMDAN), feature-cache dataset, and dedicated test evaluator. |
| `experiments/cwru/` | Experiment implementations: B0/B1 baselines, the shared KAT/ResNet training entry point, validation evaluation, cross-RPM evaluation, and metric helpers. |
| `scripts/cwru/` | Reproducible shell launchers for B2/B3/B4 and shared-fusion KAT, plus the raw-data downloader. |
| `models/` | `timm`-registered model definitions, including the CWRU KAT-Tiny variants and shared-mode fusion. |
| `rational_kat_cu/` | The KAT grouped rational-activation implementation and its CUDA/Triton support. |
| `cwru/` | CWRU download/data utility package used by `scripts/cwru/download_raw.py`. |
| `ICEEMDAN/` | Original MATLAB scripts and visualization assets. The Python implementation used by the current preprocessing pipeline is `data/cwru/iceemdan.py`; a full ICEEMDAN model comparison is not complete. |
| `tests/cwru/` | Tests for raw-data loading, splitting, preprocessing, baselines, and evaluation. |
| `docs/` | Detailed model plan, experiment results, assumptions, and limitations. |
| `archive/legacy/` | Older experiment scripts and preprocessing layouts. They are not entry points for the current cache pipeline. |
| `Datasets/` | Downloaded raw `.mat` records and generated processed caches. |
| `output/` | Training runs, checkpoints, and generated evaluation reports. |

`Datasets/` and `output/` are git-ignored; generated data and reports are local artifacts. At the repository root, `preprocess_cwru.py`, `train.py`, and `evaluate_cwru.py` are compatibility wrappers. Prefer their package entry points below. `dist_train.sh` is the distributed training launcher used by the shell scripts.

## Baseline experiment entry points

The baseline IDs below match the comparison table in the [model technical plan](docs/model-technical-plan.md). B0/B1 read raw signals directly and report validation results. B2/B3/B4 train from the raw-STFT cache and save checkpoints. These experiments use the current fixed temporal split; they do not establish generalization to independent bearing records.

### B0: time-domain features + RBF-SVM

Runs the deterministic 11-feature SVM baseline directly from raw MAT files:

```bash
uv run --frozen python -m experiments.cwru.baseline_b0 \
  --data-root Datasets/CWRU \
  --output output/cwru_baselines/b0_validation.json
```

### B1: lightweight 1D CNN

Runs the raw-vibration CNN for three seeds by default (no STFT cache required):

```bash
uv run --frozen python -m experiments.cwru.baseline_b1 \
  --data-root Datasets/CWRU \
  --seeds 42 43 44 \
  --output output/cwru_baselines/b1_validation.json
```

### Prepare the raw-STFT cache for B2/B3/B4

This default single-RPM command writes `Datasets/ProcessedCWRU_py/raw-stft/`:

```bash
uv run --frozen python -m data.cwru.preprocess \
  --data-root Datasets/CWRU \
  --output-root Datasets/ProcessedCWRU_py \
  --method raw-stft \
  --rpms 1797
```

### B2/B3/B4: image-model baselines

The launchers take a seed and output directory. Run them from the repository root through `uv` so the locked environment (including `torchrun`) is used:

```bash
for seed in 42 43 44; do
  uv run --frozen bash scripts/cwru/train_b2_resnet18.sh \
    "$seed" "output/cwru_b2_resnet18/seed_${seed}"
  uv run --frozen bash scripts/cwru/train_kat_raw_stft.sh \
    "$seed" "output/cwru_b3_kat_tiny/seed_${seed}"
  uv run --frozen bash scripts/cwru/train_b4_mlp_raw_stft.sh \
    "$seed" "output/cwru_b4_mlp/seed_${seed}"
done
```

| ID | Launcher | Model/input |
|---|---|---|
| B2 | [`scripts/cwru/train_b2_resnet18.sh`](scripts/cwru/train_b2_resnet18.sh) | ResNet-18 on one-channel raw-STFT |
| B3 | [`scripts/cwru/train_kat_raw_stft.sh`](scripts/cwru/train_kat_raw_stft.sh) | KAT-Tiny on one-channel raw-STFT |
| B4 | [`scripts/cwru/train_b4_mlp_raw_stft.sh`](scripts/cwru/train_b4_mlp_raw_stft.sh) | Same Transformer backbone with standard GELU MLP |

Each run writes `model_best.pth.tar` under a timestamped subdirectory of its output directory. For a checkpoint's validation metrics, use [`experiments/cwru/evaluate_validation.py`](experiments/cwru/evaluate_validation.py); for the dedicated temporal test split, use [`data/cwru/evaluate.py`](data/cwru/evaluate.py) (compatibility wrapper: [`evaluate_cwru.py`](evaluate_cwru.py)). Both accept the cache directory, checkpoint, model name, and optional JSON output path. Do not treat training-loop log labels as a request to evaluate the dedicated test split.

## Reproduce FMD-CWT shared-encoder K=5–7

The recorded experiment trains on 1797+1772 RPM, uses seeds 42/43/44, and selects checkpoints on the combined validation split. Cross-RPM evaluation uses the frozen checkpoints on 1750 and 1730 RPM. It does not use those RPMs for training or normalization.

### Environment and raw data

Use Python 3.10 or newer, `uv`, and a CUDA-capable GPU. From the repository root, install the locked dependencies with:

```bash
uv sync --frozen
```

The raw CWRU `.mat` files must be under `Datasets/CWRU/`. If they are missing, download the records used by this experiment:

```bash
uv run --frozen python scripts/cwru/download_raw.py \
  --experiments 12DriveEndFault \
  --rpms 1797 1772 1750 1730
```

### Preprocess training RPMs

Generate one FMD-CWT cache for each mode count. Each cache fits normalization on its training split only and is written to `Datasets/ProcessedCWRU_py/`.

```bash
for k in 5 6 7; do
  uv run --frozen python -m data.cwru.preprocess \
    --data-root Datasets/CWRU \
    --output-root Datasets/ProcessedCWRU_py \
    --method fmd-cwt \
    --fmd-mode-num "$k" \
    --rpms 1797 1772
done
```

The resulting cache directories are `fmd-cwt-modes-{5,6,7}-rpm-1797-1772`. FMD is CPU-intensive, so reuse these caches when the data and preprocessing settings have not changed. The current `cut_num=7` configuration supports K up to 7.

### Train the shared-fusion checkpoints

The training entry point is [`scripts/cwru/train_kat_shared_mode_fusion.sh`](scripts/cwru/train_kat_shared_mode_fusion.sh). It trains one seed per invocation; `DATA_PATH` and `IN_CHANS` must match the selected K.

```bash
for k in 5 6 7; do
  for seed in 42 43 44; do
    DATA_PATH="Datasets/ProcessedCWRU_py/fmd-cwt-modes-${k}-rpm-1797-1772" \
    IN_CHANS="$k" \
      uv run --frozen bash scripts/cwru/train_kat_shared_mode_fusion.sh \
        "$seed" \
        "output/cwru_fmdcwt_modes_multirpm/shared-k${k}/seed_${seed}"
  done
done
```

The script uses 50 epochs, batch size 32, AdamW, and the shared-fusion KAT model. Each best checkpoint is saved under the requested seed output directory in a timestamped run folder as `model_best.pth.tar`.

### Evaluate on 1750/1730 RPM

Use [`experiments/cwru/evaluate_rpm_generalization.py`](experiments/cwru/evaluate_rpm_generalization.py). It builds FMD-CWT windows from the target RPM records using the training cache's mode settings and applies that cache's training-fitted normalization statistics. It evaluates one checkpoint per invocation and writes one JSON result.

Example for K=5, seed 42, and 1750 RPM (replace `<run-folder>` with the timestamped folder containing `model_best.pth.tar`):

```bash
uv run --frozen python -m experiments.cwru.evaluate_rpm_generalization \
  --data-root Datasets/CWRU \
  --reference-cache Datasets/ProcessedCWRU_py/fmd-cwt-modes-5-rpm-1797-1772 \
  --rpm 1750 \
  --checkpoint output/cwru_fmdcwt_modes_multirpm/shared-k5/seed_42/<run-folder>/model_best.pth.tar \
  --model kat_tiny_swish_patch16_256x128_shared_fusion \
  --batch-size 32 \
  --device cuda \
  --output output/cwru_fmdcwt_modes_multirpm/cross-rpm/1750-k5-seed-42.json
```

Repeat for K=5/6/7, seeds 42/43/44, and RPMs 1750/1730. Each invocation recomputes the target RPM's FMD-CWT features, so a full sweep is slow. The evaluator's JSON includes per-class metrics, confusion matrix, window counts, checkpoint, and normalization source.

## Experiment reports

The current machine's generated reports are under `output/cwru_fmdcwt_modes_multirpm/reports/`:

- `shared_fusion_k5_k7_validation.json`
- `shared_fusion_k5_k7_test.json` (same-RPM temporal split)
- `shared_fusion_k5_k7_cross_rpm.json` (1750/1730)

`output/` is git-ignored, so these reports are local artifacts rather than versioned project files. Regenerate per-checkpoint reports with the evaluation command above.

The temporal test split is not a cross-RPM test. The 1750/1730 results are exploratory because those records were viewed in earlier experiments; they are not a new untouched holdout. See the technical plan for metrics, limitations, and model details.
