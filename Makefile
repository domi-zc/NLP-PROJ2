.PHONY: help setup train sweep agent

ARGS =
SWEEP = grid

help:
	@echo 'make setup                                   install the packages'
	@echo 'make train [ARGS="..."]                      one run (e.g. ARGS="--model random --learning_rate 1e-4")'
	@echo 'make sweep [SWEEP=grid]                      create a W&B sweep, prints its id'
	@echo 'make agent ID=<entity>/nlp-proj2/<sweep id>  run the sweep'

setup:
	uv sync

train:
	uv run python -m src.train $(ARGS)

sweep:
	uv run wandb sweep sweeps/$(SWEEP).yaml

agent:
	uv run wandb agent $(ID)
