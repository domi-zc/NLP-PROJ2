"""Models 1 and 2: RoBERTa gives each candidate story a score, the higher score wins."""

import lightning as L
import torch
from transformers import AutoConfig, AutoModelForMultipleChoice

from src.data import MODEL_NAME

Batch = dict[str, torch.Tensor]


def build_model(pretrained: bool) -> torch.nn.Module:
    """Model 2 loads the pretrained weights. Model 1 gets the same architecture (same
    config: 12 layers, hidden size 768, ...) with randomly initialized weights."""
    if pretrained:
        return AutoModelForMultipleChoice.from_pretrained(MODEL_NAME)
    config = AutoConfig.from_pretrained(MODEL_NAME)
    return AutoModelForMultipleChoice.from_config(config)


class ARTModule(L.LightningModule):
    def __init__(
        self,
        pretrained: bool,
        learning_rate: float = 2e-5,
        weight_decay: float = 0.1,
        warmup: float = 0.06,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = build_model(pretrained)
        # from_pretrained returns the model in eval mode (dropout off) and Lightning
        # keeps each module's mode, so both models are switched to train mode here
        self.model.train()

    def _step(self, batch: Batch, stage: str) -> torch.Tensor:
        # one score (logit) per story; the loss is the cross-entropy over both scores
        out = self.model(**batch)
        acc = (out.logits.argmax(-1) == batch["labels"]).float().mean()
        self.log_dict(
            {f"{stage}_loss": out.loss, f"{stage}_acc": acc},
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["labels"]),
        )
        return out.loss

    def training_step(self, batch: Batch, batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        self._step(batch, "val")

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        self._step(batch, "test")

    def configure_optimizers(self) -> dict:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        # 1-cycle schedule: the learning rate rises linearly during the warmup (first
        # 6% of all steps), then falls linearly to almost 0; momentum stays fixed
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.hparams.learning_rate,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=self.hparams.warmup,
            anneal_strategy="linear",
            cycle_momentum=False,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
