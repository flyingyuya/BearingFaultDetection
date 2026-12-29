#!/bin/bash
DATA_PATH=Datasets/ProcessedCWRU/STFT/

bash ./dist_train.sh 1 $DATA_PATH \
    --model kat_small_swish_patch16_256 \
    --in-chans 2 \
    --img-size 256 \
    --input-size 2 256 256 \
    --num-classes 10 \
    -b 32 \
    --opt adamw \
    --lr 1e-3 \
    --weight-decay 0.05 \
    --epochs 100 \
    --sched cosine \
    --smoothing 0.1 \
    --drop 0.2 \
    --drop-path 0.1 \
    --amp \
    --crop-pct 1.0 \
    --no-aug \
    --mean 0.485 0.456 \
    --std 0.229 0.224 \
    --model-ema \
    --model-ema-decay 0.9999 \
    --output output/kat_small_swish_patch16_256 \
    --log-wandb \
    --checkpoint-hist 1 \
    # --no-prefetcher