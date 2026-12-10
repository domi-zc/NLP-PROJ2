#!/usr/bin/env bash
# Seeds 3, 4, 13 and 21 for the best configuration of both models. Seed 42 ran in the
# sweeps (grid.yaml for model 1, pretrained.yaml for model 2): 5 seeds per model.

CONFIG="--learning_rate 1e-5 --batch_size 16 --weight_decay 0.1"
for s in 3 4 13 21; do
  make train ARGS="--model random $CONFIG --seed $s --tags seeds"
  make train ARGS="--model pretrained $CONFIG --seed $s --tags seeds"
done
