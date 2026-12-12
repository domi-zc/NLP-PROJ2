"""
Tests of the LLM prompting: the swapped question, the few-shot examples, the chat, the
closed reasoning and how the predictions combine both orders.
"""

import pandas as pd
import pytest
import torch

from src.llm import (
    close_reasoning,
    few_shot_examples,
    messages,
    metrics,
    predictions,
    question,
)

ROW = {
    "observation_1": "Ann went to the beach.",
    "observation_2": "She got a sunburn.",
    "hypothesis_1": "She had no sunscreen.",
    "hypothesis_2": "It rained all day.",
    "label": 1,
}


def test_swapped_question_exchanges_the_hypotheses() -> None:
    assert "1: She had no sunscreen.\n2: It rained all day." in question(ROW)
    swapped = question(ROW, swap=True)
    assert "1: It rained all day.\n2: She had no sunscreen." in swapped


def test_few_shot_examples_are_balanced_and_fixed_by_the_seed() -> None:
    train = pd.DataFrame(
        [{**ROW, "hypothesis_1": f"Story {i}", "label": 1 + i % 2} for i in range(20)]
    )
    shots = few_shot_examples(train, 4, seed=42)
    assert sorted(shot["label"] for shot in shots) == [1, 1, 2, 2]
    assert shots == few_shot_examples(train, 4, seed=42)


def test_chat_has_the_examples_as_earlier_turns() -> None:
    shot = {**ROW, "label": 2}
    chat = messages(ROW, swap=False, system="Be brief.", shots=[shot])
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "user"]
    assert chat[2]["content"] == "2"
    assert chat[-1]["content"] == question(ROW)


def test_closed_reasoning_ends_right_before_the_answer() -> None:
    closed = close_reasoning("<prompt>", "<think>\nIt fits.\n\n")
    assert closed == "<prompt><think>\nIt fits.\n</think>\n\n"


def test_prediction_averages_both_orders() -> None:
    probs = {
        "original": torch.tensor([[0.3, 0.1]]),
        "swapped": torch.tensor([[0.4, 0.6]]),
    }
    df = predictions(pd.DataFrame([ROW]), probs)
    assert df["p_h1_original"].item() == pytest.approx(0.75)
    assert df["p_h1_swapped"].item() == pytest.approx(0.6)
    assert df["p_h1"].item() == pytest.approx(0.675)
    assert df["prediction"].item() == 1
    assert df["answer_mass"].item() == pytest.approx(0.7)


def test_position_bias_shows_as_inconsistency_and_cancels_out() -> None:
    always_first = torch.tensor([[0.9, 0.1]])
    probs = {"original": always_first, "swapped": always_first}
    df = predictions(pd.DataFrame([ROW]), probs)
    assert df["p_h1"].item() == pytest.approx(0.5)
    assert metrics(df, "val")["val_consistency"] == 0
