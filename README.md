# NLP-PROJ2
NLP Project 2 (HSLU, HS26): Transformers and an LLM on **abductive commonsense reasoning**
([ART](https://arxiv.org/abs/1908.05739), course version
[`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26)).
Given two observations O1 (beginning of a story) and O2 (end), pick which of two hypotheses
h1/h2 better explains what happened in between. Models: (1) a randomly initialized
Transformer and (2) the same architecture pretrained, both finetuned, (3) an LLM with prompt
engineering only.

**Author:** Dominic Zybach ([domi-zc](https://github.com/domi-zc))

## References and tools
- Task and dataset: Bhagavatula et al. (2020),
  [Abductive Commonsense Reasoning](https://arxiv.org/abs/1908.05739).
- Models 1 and 2: [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base),
  Liu et al. (2019), [RoBERTa](https://arxiv.org/abs/1907.11692).
- Model 3: [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B), Qwen Team (2025),
  [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388); loaded in 8 bit with
  [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), Dettmers et al. (2022),
  [LLM.int8()](https://arxiv.org/abs/2208.07339).
- Hypothesis-only baseline: Poliak et al. (2018),
  [Hypothesis Only Baselines in NLI](https://arxiv.org/abs/1805.01042); Gururangan et al. (2018),
  [Annotation Artifacts in NLI Data](https://arxiv.org/abs/1803.02324).
- Libraries: PyTorch, PyTorch Lightning, Hugging Face `transformers` and `datasets`, Weights &
  Biases, pandas, matplotlib, pytest.
- Coding agent: Claude Code (Anthropic), see [AI acknowledgment](#ai-acknowledgment).

## Setup
Requirements:
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs
  Python 3.14 and all packages) and `make`.
- An NVIDIA GPU for training and the LLM; PyTorch is installed for CUDA 12.6. Models 1 and 2
  need about 4 GB of GPU memory, the LLM about 9 GB for its weights in 8 bit. Tests and notebook
  run without a GPU.
- A W&B account; the models are downloaded from Hugging Face on first use (Qwen3-8B: 16 GB).

The data is not part of the repository; everything goes into `data/`.

1. Dataset: download the three parquet files from the `anli/` folder of
   [`amarfurt/art-nlp-hs26`](https://huggingface.co/datasets/amarfurt/art-nlp-hs26/tree/main/anli)
   and put them, with their original names, into `data/art/`.
2. Python packages and W&B login:
```bash
make setup
uv run wandb login
```

## Running
All commands run from the project root.
```bash
make train [ARGS="..."]                      # one finetuning run (e.g. ARGS="--model random")
make sweep SWEEP=grid                        # create a W&B sweep from sweeps/<name>.yaml, prints its id
make agent ID=<entity>/nlp-proj2/<sweep id>  # run the sweep
scripts/seeds.sh                             # seeds 3, 4, 13, 21 of the chosen configuration
scripts/evaluate.sh                          # accuracy of the best checkpoints, perturbation test
scripts/hypothesis_only.sh                   # hypothesis-only baseline: train and evaluate
scripts/llm.sh                               # all LLM variants on validation
make llm ARGS="--split test --instruction short --shots 4 --wandb_run_id <id>"  # LLM once on test
make test                                    # unit, invariance and regression tests
```
Predictions are written to `results/`; the predictions of all final runs are part of the
repository, so the analysis runs without a GPU, retraining or the dataset. The analysis
(results, confusion matrices, calibration, errors, gap between validation and test, LLM variants)
is in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Approach
- **Data**: course splits train 16,801 (minus the 6 pairs with a hypothesis without letters),
  validation 1,000, test 1,532. Train and validation come from the original ART training set; the
  test set is the original ART dev set, which was adversarially filtered against BERT. Every pair
  becomes two stories in time order, "O1 h1 O2" and "O1 h2 O2" (at most 63 tokens, so nothing is
  truncated); labels 1/2 become the class indices 0/1. Tokenization with the byte-level BPE
  tokenizer of RoBERTa (50,265 tokens, so no unknown words); no lowercasing, stemming, stopword or
  punctuation removal and no other cleaning, because the pretrained model saw raw cased text and
  the two hypotheses of a pair often differ in a few words only. Each batch is padded to its
  longest story (attention mask 0 on padding).
- **Models 1 and 2**: RoBERTa-base, a Transformer encoder (12 layers, hidden size 768, 12 attention
  heads, feed-forward size 3072 with GELU, LayerNorm after each sublayer, dropout 0.1; 125M
  parameters; released in July 2019, before ART). Model 2 loads the pretrained weights, model 1 gets
  the same configuration with random weights; both use the same tokenizer and
  `AutoModelForMultipleChoice`, which gives each story one score: the output vector of `<s>` goes
  through the pooler (dense 768 + tanh), dropout and a linear layer 768 → 1 (the checkpoint has no
  pooler weights, so pooler and classifier start random in model 2 as well); the loss is the
  cross-entropy over the two scores of a pair. `from_pretrained` returns the model in eval
  mode (dropout off) and Lightning keeps that mode, so both models are switched to train mode
  explicitly (an early sweep of model 2 without dropout is invalid and not used).
- **Training**: AdamW, 1-cycle schedule (learning rate rises linearly over the first 6% of the
  steps, then falls linearly to almost 0), fp16 mixed precision (no bf16 on the RTX 2070), gradient
  clipping 1.0, early stopping on validation accuracy (patience 3, at most 10 epochs); the checkpoint
  with the best validation accuracy is kept. Batches larger than 32 use gradient accumulation (GPU
  memory). Fixed seeds, deterministic mode, all runs on the same GPU.
- **Hyperparameter search** (W&B sweeps in `sweeps/`, validation accuracy, seed 42): learning rate
  3e-6 to 1e-3 in exponential steps × batch size 16/32, batch size 64 to 256 × learning rate 1e-5
  to 1e-4, weight decay 0/0.01/0.1. If the learning rate fits, batch size and weight decay hardly
  matter. Chosen for both models: learning rate 1e-5, batch size 16, weight decay 0.1 (model 2 tied
  with batch 64; batch 16 keeps both models on one configuration). Then 5 seeds (3, 4, 13, 21, 42).
- **Hypothesis-only baseline**: the same configuration and seeds, but each candidate is only the
  hypothesis, without O1 and O2. Such a model can only use cues in the wording of the hypotheses.
- **Perturbation test**: the trained models 1 and 2 (five seeds each), without retraining,
  evaluated without O1 and O2 (only the hypotheses) and with the observations of the next pair
  (another story). A model that uses the observations gets worse in both cases.
- **Tests** (`tests/`, pytest): story format and perturbation, LLM prompt and averaging over both
  orders, invariance (swapping h1 and h2 only swaps the two scores of models 1 and 2), and a
  regression test that model 2 trains with dropout.
- **Model 3**: Qwen3-8B (8.19B parameters, Apache 2.0), prompting only. In bf16 its weights need
  15.6 GB, more than the 15 GB of the A16, so it runs in 8 bit (LLM.int8, nearly lossless,
  computation in bf16). The answer is not parsed from generated text: the prompt ends right before
  the answer, and the probabilities of the next tokens "1" and "2" are compared (renormalized over
  the two; together they always had about 100% of the probability). Every pair is asked twice, the
  second time with h1 and h2 swapped, and the prediction averages P(h1) over both orders, so a
  preference for one position cancels out. Variants on validation: short prompt (only the
  question) or detailed system prompt, each with 0 or 4 training examples (2 per label, as earlier
  chat turns); thinking mode (Qwen3 first writes its reasoning, at most 1024 tokens, sampling as
  recommended by Qwen; then the reasoning is closed and the answer read the same way) only on the
  first 100 validation pairs, because it is about 100 times slower. The best variant on
  validation ran once on test. Qwen3's training data is not public, so we cannot exclude that it
  has seen ART.

## Results
Accuracy in %, mean ± std over the seeds 3, 4, 13, 21, 42 (single runs in the W&B view). Train:
training set accuracy of the checkpoint with the best validation accuracy. The LLM is not trained
and has one run per prompt variant (no sampling, so no seeds); the 95% confidence interval of its
accuracy over the pairs is ±2.0 points on test (1,532 pairs) and ±1.5 on validation (1,000).

| Model | Train | Validation | Test | Expected ([`EXPECTATIONS.md`](EXPECTATIONS.md)) |
|---|---|---|---|---|
| Always hypothesis 1 | – | 50.8 | 51.0 | – |
| Project 1: GRU, frozen GloVe | – | 71.3 ± 0.7 | 52.5 ± 0.6 | – |
| Model 1: RoBERTa-base, random init | 80.7 ± 2.8 | 66.4 ± 0.7 | **54.0 ± 0.4** | 60 |
| Model 2: RoBERTa-base, pretrained | 98.4 ± 1.4 | 90.0 ± 0.6 | **67.4 ± 0.9** | 75 |
| Model 3: Qwen3-8B, short prompt, 4 examples | – | 93.7 | **80.2** | 65 |
| Model 1, hypothesis only | 80.5 ± 1.2 | 67.8 ± 0.3 | 54.1 ± 0.5 | – |
| Model 2, hypothesis only | 93.5 ± 4.1 | 79.0 ± 1.0 | 59.3 ± 1.0 | – |

- **Pretraining**: on test, model 2 is 13.4 points better than model 1 with the same architecture
  and hyperparameters; the LLM is another 12.8 points better without any training on ART.
- **Hypothesis only**: model 1 is about as good as with the full input (67.8 vs. 66.4% on
  validation, 54.1 vs. 54.0% on test); model 2 reaches 79.0% on validation and 59.3% on test
  (full input: 90.0% and 67.4%), so its gap between validation and test is 20 points without the
  story and 23 points with it.
- **Perturbation test** (trained models, changed input): without O1 and O2, model 2 drops to
  74.0 ± 0.4% on validation and 57.2 ± 0.7% on test, with the observations of another story to
  68.1 ± 1.3% and 56.2 ± 1.0%; model 1 stays at 65 to 66% on validation and 54 to 55% on test.
- **Heuristics**: the hypothesis that shares more words with O1 and O2 is right in 63.5% of the
  validation pairs where the overlap differs, but in 51.9% on test.
- **LLM**: the four prompt variants reach 93.0 to 93.7% on validation. On test, one order alone
  gives 75.8% / 76.5% instead of 80.2% with both orders averaged. Thinking (first 100 validation
  pairs) gives 92% instead of 90% and 97% instead of 79% consistency between the two orders, but it
  is about 100 times slower (about 21 hours for the test set, so it did not run there).
- **Calibration** (test, seed 42): mean confidence vs. accuracy is 80.7 vs. 54.3% for model 1,
  94.6 vs. 68.6% for model 2 and 85.2 vs. 80.2% for the LLM.

## Interpretation
- **Expectations**: on test, model 1 reached 54.0% instead of the expected 60%, model 2 67.4%
  instead of 75% and the LLM 80.2% instead of 65%. I overestimated how much finetuning on ART
  carries over to the adversarially filtered test set and underestimated the LLM.
- **Gap between validation and test**: most of it comes from cues in the wording of the
  hypotheses that the adversarial filtering removed from the test set. Model 1 learned only such
  cues (it is as good without the story), model 2 has almost the same gap with the hypotheses
  alone, and the word overlap heuristic works on validation but not on test. Model 2 does use the
  story (10 points on test in the perturbation test), but more than half of its lead over chance on
  validation comes from the hypotheses alone. Its overconfidence on test fits this picture.
- **Project 1**: the GRU on frozen GloVe embeddings (52.5%) and model 1 (54.0%) are both close to
  chance on test: pretrained word embeddings were not enough, and the Transformer architecture
  alone does not help either. Contextual pretraining does (model 2, 15 points above project 1),
  and the LLM is 28 points above project 1.
- **LLM**: Qwen3-8B prefers one answer position; averaging both orders removes this by
  construction and adds about 4 points on test. It is the only model whose confidence matches its
  accuracy. Its training data is not public, so part of its lead could come from having seen ART.
- **Take-aways**:
  1. Knowledge from pretraining, not the architecture, decides this task.
  2. Validation accuracy on ART overestimates what a finetuned model has learned, the filtered
  test set is the honest measure.
  3. A prompted LLM beats the finetuned models clearly without training, and reading the answer
  probabilities in both orders is cheap and matters.

## AI acknowledgment
Claude Code was used as a coding assistant throughout the project: together with me it wrote the
code in `src/`, `scripts/`, `sweeps/` and `tests/`, the analysis notebook and the documentation.
All decisions were my own. In detail, Claude Code:
- compared the options before each decision (models, LLM and quantization, search ranges, prompt
  variants, additional analyses); I chose among them;
- wrote the code, the tests and the notebook to my decisions and ran the checks (tests, short
  trial runs, GPU memory measurements);
- monitored training;
- computed the numbers in the notebook and in this README from the saved predictions and drafted
  the texts, which I checked;
- explained the code and the concepts to me step by step for the presentation.

The expected accuracies in [`EXPECTATIONS.md`](EXPECTATIONS.md) are my own (committed before the
first training run).

## License
[MIT](LICENSE)
