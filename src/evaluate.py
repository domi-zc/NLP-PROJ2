"""
Evaluate the best checkpoint of finetuning runs (models 1 and 2) on train, validation
and test. The predictions for validation and test are saved for the error analysis,
and the results are added to the W&B run of each checkpoint.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import wandb

from src.data import ARTDataModule, load_splits
from src.models import ARTModule
from src.train import WANDB_PROJECT

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SPLITS = {"train": "train", "val": "validation", "test": "test"}


@torch.no_grad()
def predict(model: ARTModule, loader) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Scores of both stories of every example, computed in the same mixed precision as
    during training, and the labels (0 = hypothesis 1, 1 = hypothesis 2).
    """
    logits, labels = [], []
    for batch in loader:
        batch = {key: value.to(model.device) for key, value in batch.items()}
        labels.append(batch.pop("labels").cpu())
        with torch.autocast("cuda", dtype=torch.float16):
            logits.append(model.model(**batch).logits.float().cpu())
    return torch.cat(logits), torch.cat(labels)


def evaluate(
    checkpoint: str, dm: ARTDataModule, data: dict[str, pd.DataFrame]
) -> tuple[str, str, dict[str, float]]:
    """
    Accuracy and loss of one checkpoint on all three splits. The checkpoint folder is
    named <W&B run id>-<run name> (see src/train.py).
    """
    run_id, name = Path(checkpoint).parent.name.split("-", 1)
    model = ARTModule.load_from_checkpoint(checkpoint).to("cuda").eval()
    results = {}
    for prefix, split in SPLITS.items():
        logits, labels = predict(model, dm.loader(split))
        predictions = logits.argmax(-1)
        results[f"{prefix}_acc"] = (predictions == labels).float().mean().item()
        results[f"{prefix}_loss"] = F.cross_entropy(logits, labels).item()
        if split in data:
            df = data[split].copy()
            df["p_h1"] = logits.softmax(-1)[:, 0].numpy()
            df["prediction"] = predictions.numpy() + 1
            df.to_csv(RESULTS_DIR / f"{name}-{prefix}.csv", index=False)
    return run_id, name, results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", help="best-*.ckpt files")
    parser.add_argument(
        "--hypothesis_only", action="store_true", help="checkpoints of this baseline"
    )
    args = parser.parse_args()

    dm = ARTDataModule(batch_size=64, hypothesis_only=args.hypothesis_only)
    dm.setup()
    splits = load_splits()
    data = {split: splits[split].to_pandas() for split in ["validation", "test"]}
    RESULTS_DIR.mkdir(exist_ok=True)

    rows = []
    for checkpoint in args.checkpoints:
        run_id, name, results = evaluate(checkpoint, dm, data)
        print(
            f"{name}: val_acc {results['val_acc']:.4f} ({Path(checkpoint).stem}), "
            f"test_acc {results['test_acc']:.4f}"
        )
        run = wandb.init(project=WANDB_PROJECT, id=run_id, resume="must")
        run.summary.update(
            {
                "best_train_acc": results["train_acc"],
                "test_acc": results["test_acc"],
                "test_loss": results["test_loss"],
            }
        )
        run.finish()
        rows.append({"group": name.rsplit("-seed", 1)[0], **results})

    columns = ["train_acc", "val_acc", "test_acc"]
    accuracies = pd.DataFrame(rows).groupby("group")[columns]
    print((accuracies.agg(["mean", "std"]) * 100).round(1).to_string())


if __name__ == "__main__":
    main()
