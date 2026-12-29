#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
DATA_PATH="${DATA_PATH:-Datasets/ProcessedCWRU_py/raw-stft/}"
IN_CHANS="${IN_CHANS:-1}"
SEED="${1:-42}"
OUTPUT_DIR="${2:-output/cwru_b2_resnet18/seed_${SEED}}"

bash ./dist_train.sh 1 "$DATA_PATH" \
    --model resnet18 \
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
    --amp \
    --crop-pct 1.0 \
    --no-aug \
    --workers 0 \
    --output "$OUTPUT_DIR" \
    --checkpoint-hist 1
