#!/usr/bin/env bash
# Baseline without the observations: how far do cues in the hypotheses alone go?
# Same configuration and seeds as the main runs, then evaluation.

CONFIG="--learning_rate 1e-5 --batch_size 16 --weight_decay 0.1 --hypothesis_only"
for s in 42 3 4 13 21; do
  make train ARGS="--model random $CONFIG --seed $s --tags hypothesis-only"
  make train ARGS="--model pretrained $CONFIG --seed $s --tags hypothesis-only"
done
CHECKPOINTS=$(echo checkpoints/*-hypothesis-only-*/best-*.ckpt)
make evaluate ARGS="--hypothesis_only $CHECKPOINTS"
