"""
Tests of the data functions: story format, hypothesis-only input, observations of
another story (perturbation test), invalid pairs and the dataset files.
"""

import pytest

from src.data import ART_DIR, is_valid, load_splits, stories, with_other_observations

ROW = {
    "observation_1": "Ann went to the beach.",
    "observation_2": "She got a sunburn.",
    "hypothesis_1": "She had no sunscreen.",
    "hypothesis_2": "It rained all day.",
    "label": 1,
}
NEXT = {
    "observation_1": "Tom lost his keys.",
    "observation_2": "He found them in his bag.",
    "hypothesis_1": "He searched the whole house.",
    "hypothesis_2": "He bought a new car.",
    "label": 1,
}


def test_stories_are_in_time_order() -> None:
    assert stories(ROW) == [
        "Ann went to the beach. She had no sunscreen. She got a sunburn.",
        "Ann went to the beach. It rained all day. She got a sunburn.",
    ]


def test_hypothesis_only_leaves_out_the_observations() -> None:
    assert stories(ROW, hypothesis_only=True) == [
        "She had no sunscreen.",
        "It rained all day.",
    ]


def test_other_observations_come_from_the_next_pair() -> None:
    observations = ["observation_1", "observation_2"]
    first, last = with_other_observations([ROW, NEXT])
    assert first == {**ROW, **{o: NEXT[o] for o in observations}}
    assert last == {**NEXT, **{o: ROW[o] for o in observations}}


def test_hypothesis_without_letters_is_invalid() -> None:
    assert is_valid(ROW)
    assert not is_valid({**ROW, "hypothesis_2": "..."})


@pytest.mark.skipif(not ART_DIR.exists(), reason="dataset not downloaded")
def test_splits_have_the_expected_size_and_labels() -> None:
    splits = load_splits()
    sizes = {name: len(split) for name, split in splits.items()}
    assert sizes == {"train": 16801, "validation": 1000, "test": 1532}
    for split in splits.values():
        assert set(split["label"]) == {1, 2}
