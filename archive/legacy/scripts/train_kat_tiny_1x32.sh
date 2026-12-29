#!/bin/bash
DATA_PATH=Datasets/ProcessedCWRU/STFT/

bash ./dist_train.sh 1 $DATA_PATH \
    --model kat_tiny_swish_patch16_256 \
    --in-chans 30 \
    --img-size 256 \
    --input-size 30 256 256 \
    --num-classes 10 \
    -b 4 \
    --opt adamw \
    --lr 1e-3 \
    --weight-decay 0.05 \
    --epochs 50 \
    --sched cosine \
    --smoothing 0.1 \
    --drop 0.2 \
    --drop-path 0.1 \
    --amp \
    --crop-pct 1.0 \
    --no-aug \
    --mean 0.0018 0.0003 0.0005 0.0004 -0.0002 0.0003 -0.0009 0.0011 -0.0002 0.0001 0.0002 0.0002 -0.0001 0.0001 0.0000 -0.0001 0.0000 0.0000 -0.0000 0.0000 -0.0000 0.0000 0.0000 -0.0000 -0.0000 0.0000 -0.0000 0.0000 0.0000 -0.0000 \
    --std 8.9563 9.0474 2.7873 2.7980 1.4303 1.4145 1.4561 1.4510 1.1877 1.2069 0.6450 0.6485 0.4033 0.4150 0.2833 0.2793 0.2101 0.2070 0.1442 0.1506 0.1133 0.1366 0.0986 0.1406 0.0651 0.1159 0.0511 0.1118 0.0273 0.0805 \
    --model-ema \
    --model-ema-decay 0.9999 \
    --output output/kat_tiny_swish_patch16_256 \
    --log-wandb \
    --checkpoint-hist 1 \
    # --no-prefetcher