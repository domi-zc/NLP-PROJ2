#!/usr/bin/env bash
# Seeds for the chosen configuration of both models; seed 42 ran in the sweeps.

CONFIG="--learning_rate 1e-5 --batch_size 16 --weight_decay 0.1"
for s in 3 4 13 21; do
  make train ARGS="--model random $CONFIG --seed $s --tags seeds"
  make train ARGS="--model pretrained $CONFIG --seed $s --tags seeds"
done
