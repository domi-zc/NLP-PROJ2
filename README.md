# NLP-PROJ2
NLP Project 2 (HSLU, HS26): Transformers and an LLM on **abductive commonsense reasoning**
([ART](https://arxiv.org/abs/1908.05739), course version
[`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)).
Given two observations O1 (beginning of a story) and O2 (end), pick which of two hypotheses
h1/h2 better explains what happened in between. Models: (1) a randomly initialized
Transformer and (2) the same architecture pretrained, both finetuned, (3) an LLM with prompt
engineering only. Comparison: the models of [Project 1](https://github.com/domi-zc/NLP-PROJ1).

**Author:** Dominic Zybach ([domi-zc](https://github.com/domi-zc))

## References and tools
- Task and dataset: Bhagavatula et al. (2020),
  [Abductive Commonsense Reasoning](https://arxiv.org/abs/1908.05739).

## Setup
The data is not part of the repository; everything goes into `data/`.

1. Dataset: download the three parquet files from the `anli/` folder of
   [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26/tree/main/anli)
   and put them, with their original names, into `data/art/`.
2. Python packages and W&B login:
```bash
uv sync
uv run wandb login
```
