#!/usr/bin/env bash
# All LLM prompt variants on validation; thinking only on the first 100 (much slower).
# uv instead of make: make may be missing on the GPUHub.

for instruction in short detailed; do
  for shots in 0 4; do
    uv run python -m src.llm --instruction $instruction --shots $shots
  done
done
uv run python -m src.llm --instruction detailed --thinking --limit 100
