"""Finetune model 1 (random weights) or model 2 (pretrained RoBERTa) on ART."""

import argparse

import lightning as L
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger

from src.data import ARTDataModule
from src.models import ARTModule

WANDB_PROJECT = "nlp-proj2"


def parse_args() -> argparse.Namespace:
    # defaults: finetuning setup of the RoBERTa paper (Liu et al., 2019, table 10)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["random", "pretrained"], default="pretrained"
    )
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tags", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed)

    dm = ARTDataModule(batch_size=args.batch_size)
    model = ARTModule(
        pretrained=args.model == "pretrained",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # runs that differ only in the seed share a group: W&B shows their mean and spread
    group = (
        f"{args.model}-lr{args.learning_rate:g}-bs{args.batch_size}"
        f"-wd{args.weight_decay:g}"
    )
    name = f"{group}-seed{args.seed}"
    logger = WandbLogger(
        project=WANDB_PROJECT,
        name=name,
        group=group,
        tags=[args.model, *args.tags],
        config=vars(args),
    )
    checkpoint = ModelCheckpoint(
        dirpath=f"checkpoints/{logger.experiment.id}-{name}",
        filename="best-{epoch}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_weights_only=True,  # 0.5 GB; without the optimizer state (no resuming)
    )
    early_stopping = EarlyStopping(
        monitor="val_acc", mode="max", patience=args.patience
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        precision="16-mixed",  # the RTX 2070 has no bfloat16
        gradient_clip_val=1.0,
        logger=logger,
        callbacks=[checkpoint, early_stopping, LearningRateMonitor()],
        log_every_n_steps=20,
        deterministic=True,
    )
    trainer.fit(model, datamodule=dm)

    logger.experiment.summary["best_val_acc"] = checkpoint.best_model_score.item()
    logger.experiment.summary["best_checkpoint"] = checkpoint.best_model_path
    logger.experiment.finish()


if __name__ == "__main__":
    main()
