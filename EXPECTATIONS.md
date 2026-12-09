# Expectations

Expected best **test accuracy** of each model before running the experiments.

| Model | Expected test accuracy |
|---|---|
| Model 1: RoBERTa-base architecture, randomly initialized, finetuned | 60% |
| Model 2: RoBERTa-base, pretrained, finetuned | 75% |
| Model 3: LLM with 8B+ parameters, prompt engineering only | 65% |

Reference points:
- Humans reach 91.4% on ART, BERT-Large finetuned on the full original training set
  (about 10× more pairs than here) 68.9% (Bhagavatula et al., 2020).
- Project 1 (frozen GloVe embeddings): always choosing h1 51.0%, best model (GRU, mean
  over 5 seeds) 52.5%.
