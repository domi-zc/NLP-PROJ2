"""
ART data: load the parquet files, turn each pair into two stories, build batches.
"""

from pathlib import Path

import lightning as L
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForMultipleChoice

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ART_DIR = DATA_DIR / "art"
SPLITS = ["train", "validation", "test"]
HYPOTHESES = ["hypothesis_1", "hypothesis_2"]
MODEL_NAME = "FacebookAI/roberta-base"


def load_splits() -> DatasetDict:
    files = {s: str(ART_DIR / f"{s}-00000-of-00001.parquet") for s in SPLITS}
    missing = [f for f in files.values() if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing dataset files (see README): {missing}")
    return load_dataset("parquet", data_files=files)


def is_valid(row: dict) -> bool:
    """
    False for the 6 training pairs that have a hypothesis without any letter.
    """
    return all(any(c.isalpha() for c in row[h]) for h in HYPOTHESES)


def stories(row: dict, hypothesis_only: bool = False) -> list[str]:
    """
    Both candidates as a story in time order: O1, hypothesis, O2. With hypothesis_only
    only the hypotheses, for a baseline that cannot use the observations.
    """
    if hypothesis_only:
        return [row[h] for h in HYPOTHESES]
    o1, o2 = row["observation_1"], row["observation_2"]
    return [f"{o1} {row[h]} {o2}" for h in HYPOTHESES]


def with_other_observations(rows: list[dict]) -> list[dict]:
    """
    For the perturbation test: every pair gets the observations of the next pair (the
    last pair those of the first), so the hypotheses no longer fit the story.
    """
    observations = ["observation_1", "observation_2"]
    following = rows[1:] + rows[:1]
    return [
        {**row, **{key: other[key] for key in observations}}
        for row, other in zip(rows, following)
    ]


class ARTDataModule(L.LightningDataModule):
    def __init__(self, batch_size: int = 32, hypothesis_only: bool = False):
        super().__init__()
        self.batch_size = batch_size
        self.hypothesis_only = hypothesis_only
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.collate = DataCollatorForMultipleChoice(self.tokenizer)

    def encode(self, row: dict) -> dict:
        encoding = self.tokenizer(stories(row, self.hypothesis_only))
        return {**encoding, "label": row["label"] - 1}

    def setup(self, stage: str | None = None) -> None:
        if hasattr(self, "splits"):
            return
        splits = load_splits()
        splits["train"] = splits["train"].filter(is_valid)
        self.splits = splits.map(
            self.encode, remove_columns=splits["train"].column_names
        )

    def loader(self, split: str, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            self.splits[split],
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=self.collate,
        )

    def train_dataloader(self) -> DataLoader:
        return self.loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self.loader("validation")

    def test_dataloader(self) -> DataLoader:
        return self.loader("test")
