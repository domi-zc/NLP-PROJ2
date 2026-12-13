"""
Finetune model 1 (random weights) or model 2 (pretrained RoBERTa) on ART.
"""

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
GPU_BATCH = 32


def parse_args() -> argparse.Namespace:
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
    parser.add_argument(
        "--hypothesis_only", action="store_true", help="input without observations"
    )
    parser.add_argument("--tags", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed)

    accumulate = max(1, args.batch_size // GPU_BATCH)
    dm = ARTDataModule(
        batch_size=args.batch_size // accumulate,
        hypothesis_only=args.hypothesis_only,
    )
    model = ARTModule(
        pretrained=args.model == "pretrained",
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    variant = f"{args.model}-hypothesis-only" if args.hypothesis_only else args.model
    group = (
        f"{variant}-lr{args.learning_rate:g}-bs{args.batch_size}"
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
        save_weights_only=True,
    )
    early_stopping = EarlyStopping(
        monitor="val_acc", mode="max", patience=args.patience
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        precision="16-mixed",
        gradient_clip_val=1.0,
        accumulate_grad_batches=accumulate,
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
