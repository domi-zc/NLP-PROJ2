#!/usr/bin/env bash
# The four LLM variants without thinking on the validation set: short or detailed
# instruction, each without and with 4 examples from the training set.

for instruction in short detailed; do
  for shots in 0 4; do
    make llm ARGS="--instruction $instruction --shots $shots"
  done
done
