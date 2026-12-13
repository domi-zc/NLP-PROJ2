#!/usr/bin/env bash
# Evaluation and perturbation test of the best checkpoint of each seed run.
# By run id: the invalid run 6qlom57x (no dropout) has the same name as wohgglzz.

MODEL_1="8ybi9bkn jq9tgmy0 yao226ix ksox5il5 slj93izj"
MODEL_2="wohgglzz vpkw7pyx 8cwp1461 380xlh3z xqj77kh7"

CHECKPOINTS=""
for id in $MODEL_1 $MODEL_2; do
  CHECKPOINTS="$CHECKPOINTS $(ls checkpoints/$id-*/best-*.ckpt)"
done
make evaluate ARGS="$CHECKPOINTS"
make perturbation ARGS="$CHECKPOINTS"
