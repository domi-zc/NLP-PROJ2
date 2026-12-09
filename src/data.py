"""ART data: load the parquet files, turn each pair into two stories, build batches."""

from pathlib import Path

import lightning as L
from datasets import DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForMultipleChoice

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ART_DIR = DATA_DIR / "art"
SPLITS = ["train", "validation", "test"]
HYPOTHESES = ["hypothesis_1", "hypothesis_2"]
MODEL_NAME = "FacebookAI/roberta-base"  # models 1 and 2 share this tokenizer


def load_splits() -> DatasetDict:
    files = {s: str(ART_DIR / f"{s}-00000-of-00001.parquet") for s in SPLITS}
    missing = [f for f in files.values() if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing dataset files (see README): {missing}")
    return load_dataset("parquet", data_files=files)


def is_valid(row: dict) -> bool:
    """False for the 6 training pairs that have a hypothesis without any letter."""
    return all(any(c.isalpha() for c in row[h]) for h in HYPOTHESES)


def stories(row: dict) -> list[str]:
    """Both candidates as a story in time order: O1, hypothesis, O2."""
    o1, o2 = row["observation_1"], row["observation_2"]
    return [f"{o1} {row[h]} {o2}" for h in HYPOTHESES]


class ARTDataModule(L.LightningDataModule):
    def __init__(self, batch_size: int = 32):
        super().__init__()
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        # pads all stories of a batch to the same length: (batch, 2 candidates, tokens)
        self.collate = DataCollatorForMultipleChoice(self.tokenizer)

    def encode(self, row: dict) -> dict:
        # the longest story has 63 tokens, so nothing needs to be truncated
        encoding = self.tokenizer(stories(row))
        return {**encoding, "label": row["label"] - 1}  # labels 1/2 -> class index 0/1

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
