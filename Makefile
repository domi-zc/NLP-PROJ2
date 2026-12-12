.PHONY: help setup train sweep agent evaluate perturbation llm test

ARGS =
SWEEP = grid

help:
	@echo 'make setup                                   install the packages'
	@echo 'make train [ARGS="..."]                      one run (e.g. ARGS="--model random --learning_rate 1e-4")'
	@echo 'make sweep [SWEEP=grid]                      create a W&B sweep, prints its id'
	@echo 'make agent ID=<entity>/nlp-proj2/<sweep id>  run the sweep'
	@echo 'make evaluate ARGS="<checkpoints>"           train/val/test accuracy of checkpoints'
	@echo 'make perturbation ARGS="<checkpoints>"       accuracy with perturbed observations'
	@echo 'make llm [ARGS="..."]                        LLM on validation (e.g. ARGS="--shots 4")'
	@echo 'make test                                    run the tests'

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

perturbation:
	uv run python -m src.perturbation $(ARGS)

llm:
	uv run python -m src.llm $(ARGS)

test:
	uv run pytest
