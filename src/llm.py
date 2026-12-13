"""
Model 3: an LLM (Qwen3-8B) answers ART with prompting only, without any training.

The answer is read from the probabilities of the next token instead of parsing text:
the prompt ends right before the answer, and we compare P("1") with P("2"). With
thinking, the model first writes its reasoning; then the reasoning is closed and the
answer is read the same way. Every example is asked twice, the second time with the
two hypotheses swapped (invariance test). The prediction averages both orders, so a
preference for the first or the second position cancels out.
"""

import argparse
import time
import pandas as pd
import torch
import wandb

from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data import is_valid, load_splits
from src.train import WANDB_PROJECT

MODEL_NAME = "Qwen/Qwen3-8B"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
THINK_END = "</think>"
ORDERS = ["original", "swapped"]

SYSTEM_PROMPTS = {
    "short": None,
    "detailed": (
        "You are an expert in commonsense reasoning. You get the beginning and the end "
        "of a short story, but the middle is missing. Two hypotheses describe what "
        "might have happened in between. Pick the hypothesis that makes the whole "
        "story most plausible: it has to fit the beginning, and it has to explain why "
        "the story ends the way it does. Often both hypotheses fit the beginning, so "
        "check carefully which one leads to the ending. Answer only with the number "
        "of the better hypothesis (1 or 2)."
    ),
}


def question(row: dict, swap: bool = False) -> str:
    h1, h2 = row["hypothesis_1"], row["hypothesis_2"]
    if swap:
        h1, h2 = h2, h1
    return (
        f"Beginning of the story: {row['observation_1']}\n"
        f"End of the story: {row['observation_2']}\n\n"
        "Which hypothesis better explains what happened in between?\n"
        f"1: {h1}\n2: {h2}\n\nAnswer with 1 or 2."
    )


def few_shot_examples(train: pd.DataFrame, n: int, seed: int) -> list[dict]:
    """
    n training examples, half with answer 1 and half with answer 2 (in random
    order), so that the examples do not favour one answer.
    """
    halves = [
        train[train["label"] == answer].sample(n // 2, random_state=seed)
        for answer in (1, 2)
    ]
    return pd.concat(halves).sample(frac=1, random_state=seed).to_dict("records")


def messages(
    row: dict, swap: bool, system: str | None, shots: list[dict]
) -> list[dict]:
    """
    The chat: optional system prompt, the examples as earlier question/answer
    turns, then the question for this row.
    """
    chat = [{"role": "system", "content": system}] if system else []
    for shot in shots:
        chat.append({"role": "user", "content": question(shot)})
        chat.append({"role": "assistant", "content": str(shot["label"])})
    chat.append({"role": "user", "content": question(row, swap)})
    return chat


def close_reasoning(prompt: str, reasoning: str) -> str:
    """
    Prompt and reasoning, closed like a finished reasoning, so that the next token
    is the answer (also when the token budget stopped the reasoning early).
    """
    return f"{prompt}{reasoning.rstrip()}\n{THINK_END}\n\n"


def load_model(name: str, bits: int) -> torch.nn.Module:
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    quantization = BitsAndBytesConfig(load_in_8bit=True) if bits == 8 else None
    return AutoModelForCausalLM.from_pretrained(
        name,
        dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map="cuda",
        quantization_config=quantization,
    )


@torch.no_grad()
def answer_probs(
    model: torch.nn.Module, tokenizer, prompts: list[str], batch_size: int
) -> torch.Tensor:
    """
    Probabilities that the next token after each prompt is "1" or "2": (n, 2).
    """
    ids = tokenizer.convert_tokens_to_ids(["1", "2"])
    probs = []
    for i in tqdm(range(0, len(prompts), batch_size), desc="answers"):
        chunk = prompts[i : i + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True)
        logits = model(**batch.to(model.device), logits_to_keep=1).logits[:, -1]
        probs.append(logits.float().softmax(-1)[:, ids].cpu())
    return torch.cat(probs)


@torch.no_grad()
def think(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_tokens: int,
) -> tuple[list[str], list[int], list[bool]]:
    """
    Let the model reason after each prompt until it closes its reasoning or uses
    up the token budget. Returns the reasoning, its length in tokens and whether the
    budget cut it.
    """
    stop = [tokenizer.convert_tokens_to_ids(THINK_END), tokenizer.eos_token_id]
    reasonings, lengths, cut = [], [], []
    for i in tqdm(range(0, len(prompts), batch_size), desc="thinking"):
        chunk = prompts[i : i + batch_size]
        batch = tokenizer(chunk, return_tensors="pt", padding=True)
        out = model.generate(
            **batch.to(model.device),
            max_new_tokens=max_tokens,
            eos_token_id=stop,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
        )
        for tokens in out[:, batch["input_ids"].shape[1] :]:
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            reasonings.append(text.split(THINK_END)[0])
            lengths.append(int((tokens != tokenizer.pad_token_id).sum()))
            cut.append(THINK_END not in text)
    return reasonings, lengths, cut


def predictions(
    data: pd.DataFrame, probs: dict[str, torch.Tensor]
) -> pd.DataFrame:
    """
    Per example: P(h1) in both orders (normalized over the answers 1 and 2), their
    mean and the prediction (1 or 2).
    """
    df = data.copy()
    original, swapped = probs["original"], probs["swapped"]
    df["p_h1_original"] = (original[:, 0] / original.sum(1)).numpy()
    df["p_h1_swapped"] = (swapped[:, 1] / swapped.sum(1)).numpy()
    df["p_h1"] = (df["p_h1_original"] + df["p_h1_swapped"]) / 2
    df["prediction"] = (df["p_h1"] < 0.5).astype(int) + 1
    df["answer_mass"] = ((original.sum(1) + swapped.sum(1)) / 2).numpy()
    return df


def metrics(df: pd.DataFrame, split: str) -> dict[str, float]:
    pred_original = (df["p_h1_original"] < 0.5).astype(int) + 1
    pred_swapped = (df["p_h1_swapped"] < 0.5).astype(int) + 1
    return {
        f"{split}_acc": (df["prediction"] == df["label"]).mean(),
        f"{split}_acc_original": (pred_original == df["label"]).mean(),
        f"{split}_acc_swapped": (pred_swapped == df["label"]).mean(),
        f"{split}_consistency": (pred_original == pred_swapped).mean(),
        f"{split}_answer_mass": df["answer_mass"].mean(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--instruction", choices=list(SYSTEM_PROMPTS), default="short")
    parser.add_argument("--shots", type=int, default=0, help="examples (even number)")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max_thinking_tokens", type=int, default=1024)
    parser.add_argument("--bits", type=int, choices=[8, 16], default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--limit", type=int, help="only the first n examples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb_run_id", help="add the results to this existing run")
    parser.add_argument("--tags", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    splits = load_splits()
    data = splits[args.split].to_pandas()
    if args.limit:
        data = data.head(args.limit)
    train = splits["train"].filter(is_valid).to_pandas()
    shots = few_shot_examples(train, args.shots, args.seed) if args.shots else []

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = load_model(args.model, args.bits)

    start = time.time()
    system = SYSTEM_PROMPTS[args.instruction]
    df = data.copy()
    probs = {}
    for order in ORDERS:
        prompts = [
            tokenizer.apply_chat_template(
                messages(row, order == "swapped", system, shots),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=args.thinking,
            )
            for row in data.to_dict("records")
        ]
        if args.thinking:
            reasonings, lengths, cut = think(
                model, tokenizer, prompts, args.batch_size, args.max_thinking_tokens
            )
            prompts = [close_reasoning(p, r) for p, r in zip(prompts, reasonings)]
            df[f"reasoning_{order}"] = reasonings
            df[f"thinking_tokens_{order}"] = lengths
            df[f"thinking_cut_{order}"] = cut
        probs[order] = answer_probs(model, tokenizer, prompts, args.batch_size)
    df = predictions(df, probs)

    split = "val" if args.split == "validation" else "test"
    results = metrics(df, split)
    if args.thinking:
        columns = [f"thinking_tokens_{o}" for o in ORDERS]
        results[f"{split}_thinking_tokens"] = df[columns].to_numpy().mean()
        columns = [f"thinking_cut_{o}" for o in ORDERS]
        results[f"{split}_thinking_cut"] = df[columns].to_numpy().mean()
    results[f"{split}_minutes"] = (time.time() - start) / 60

    name = f"llm-{args.instruction}-shots{args.shots}"
    name += "-thinking" if args.thinking else ""
    name += f"-limit{args.limit}" if args.limit else ""
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / f"{name}-{split}.csv", index=False)
    for key, value in results.items():
        print(f"{key} = {value:.4f}")

    if args.wandb_run_id:
        run = wandb.init(project=WANDB_PROJECT, id=args.wandb_run_id, resume="must")
    else:
        run = wandb.init(
            project=WANDB_PROJECT,
            name=name,
            tags=["llm", *args.tags],
            config=vars(args),
        )
    run.summary.update(results)
    run.finish()


if __name__ == "__main__":
    main()
