#!/usr/bin/env bash
# All LLM runs on the validation set. Without thinking: short or detailed instruction,
# each without and with 4 examples from the training set. With thinking only on the
# first 100 examples, because writing the reasoning takes much longer. The runs call
# uv directly (not make) because make is not necessarily installed on the GPUHub.

for instruction in short detailed; do
  for shots in 0 4; do
    uv run python -m src.llm --instruction $instruction --shots $shots
  done
done
uv run python -m src.llm --instruction detailed --thinking --limit 100
