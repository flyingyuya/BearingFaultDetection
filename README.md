# Bearing Fault Detection

This repository contains CWRU bearing-fault preprocessing, KAT/ResNet models, and experiment runners. The current FMD-CWT shared-encoder results and their interpretation are documented in [the model technical plan](docs/model-technical-plan.md), section 5.5.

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
