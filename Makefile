.PHONY: help setup train sweep agent evaluate llm

ARGS =
SWEEP = grid

help:
	@echo 'make setup                                   install the packages'
	@echo 'make train [ARGS="..."]                      one run (e.g. ARGS="--model random --learning_rate 1e-4")'
	@echo 'make sweep [SWEEP=grid]                      create a W&B sweep, prints its id'
	@echo 'make agent ID=<entity>/nlp-proj2/<sweep id>  run the sweep'
	@echo 'make evaluate ARGS="<checkpoints>"           train/val/test accuracy of checkpoints'
	@echo 'make llm [ARGS="..."]                        LLM on validation (e.g. ARGS="--shots 4")'

setup:
	uv sync

train:
	uv run python -m src.train $(ARGS)

sweep:
	uv run wandb sweep sweeps/$(SWEEP).yaml

agent:
	uv run wandb agent $(ID)

evaluate:
	uv run python -m src.evaluate $(ARGS)

llm:
	uv run python -m src.llm $(ARGS)
