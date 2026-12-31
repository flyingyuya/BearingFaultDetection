#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
DATA_PATH="${DATA_PATH:-Datasets/ProcessedCWRU_py/development/fmd-cwt-rpm-1797-1772/}"
IN_CHANS="${IN_CHANS:-2}"
SEED="${1:-42}"
OUTPUT_DIR="${2:-output/cwru_fmdcwt_shared_fusion/seed_${SEED}}"

bash ./dist_train.sh 1 "$DATA_PATH" \
    --model kat_tiny_swish_patch16_256x128_shared_fusion \
    --in-chans "$IN_CHANS" \
    --input-size "$IN_CHANS" 256 128 \
    --num-classes 10 \
    -b 32 \
    --opt adamw \
    --lr 1e-3 \
    --weight-decay 0.05 \
    --epochs 50 \
    --sched cosine \
    --seed "$SEED" \
    --smoothing 0.1 \
    --drop 0.2 \
    --drop-path 0.1 \
    --amp \
    --crop-pct 1.0 \
    --no-aug \
    --output "$OUTPUT_DIR" \
    --checkpoint-hist 1
