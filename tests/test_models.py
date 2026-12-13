"""
Tests of models 1 and 2: the order of the hypotheses does not matter, and the pretrained
model trains with dropout.
"""

import lightning as L
import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data import MODEL_NAME, ARTDataModule, stories
from src.models import ARTModule, build_model

ROW = {
    "observation_1": "Ann went to the beach.",
    "observation_2": "She got a sunburn.",
    "hypothesis_1": "She had no sunscreen.",
    "hypothesis_2": "It rained all day.",
    "label": 1,
}


def test_swapping_the_hypotheses_swaps_the_scores() -> None:
    """
    Invariance test: the multiple-choice model scores every candidate story on its own,
    so swapping h1 and h2 only swaps the two scores (unlike the LLM, which reads both
    hypotheses in one prompt and can prefer a position).
    """
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def scores(row: dict) -> torch.Tensor:
        batch = tokenizer(stories(row), padding=True, return_tensors="pt")
        with torch.no_grad():
            return model(**{k: v.unsqueeze(0) for k, v in batch.items()}).logits[0]

    swapped = {
        **ROW,
        "hypothesis_1": ROW["hypothesis_2"],
        "hypothesis_2": ROW["hypothesis_1"],
    }
    assert torch.allclose(scores(ROW), scores(swapped).flip(0), atol=1e-5)


class TrainingMode(L.Callback):
    """
    Records before every training step whether all layers are in training mode.
    """

    def __init__(self) -> None:
        self.modes: list[bool] = []

    def on_train_batch_start(
        self, trainer: L.Trainer, module: L.LightningModule, batch: dict, index: int
    ) -> None:
        self.modes.append(all(layer.training for layer in module.modules()))


def test_pretrained_model_trains_with_dropout() -> None:
    """
    Regression test: from_pretrained returns the model in eval mode (dropout off) and
    Lightning keeps that mode, so ARTModule has to switch it to training mode itself.
    Without that, model 2 trained without dropout in an early sweep.
    """
    assert not build_model(pretrained=True).training
    dm = ARTDataModule()
    loader = DataLoader([dm.encode(ROW)] * 2, batch_size=2, collate_fn=dm.collate)
    spy = TrainingMode()
    trainer = L.Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[spy],
    )
    trainer.fit(ARTModule(pretrained=True), loader, loader)
    assert spy.modes == [True]
