"""
Perturbation test of models 1 and 2 without retraining: the best checkpoints are
evaluated on validation and test with the full input, without the observations (only
the hypotheses) and with the observations of another story. A model that uses the
observations gets worse without them and even more with observations that do not fit.
"""

import argparse
import pandas as pd

from pathlib import Path
from torch.utils.data import DataLoader

from src.data import ARTDataModule, load_splits, with_other_observations
from src.evaluate import RESULTS_DIR, predict
from src.models import ARTModule


def loader(rows: list[dict], dm: ARTDataModule) -> DataLoader:
    """
    Batches of 64 pairs, encoded like in training (stories or only the hypotheses).
    """
    encoded = [dm.encode(row) for row in rows]
    return DataLoader(encoded, batch_size=64, collate_fn=dm.collate)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", help="best-*.ckpt files")
    args = parser.parse_args()

    full, hypotheses = ARTDataModule(), ARTDataModule(hypothesis_only=True)
    splits = load_splits()
    inputs = {}
    for prefix, split in [("val", "validation"), ("test", "test")]:
        rows = list(splits[split])
        inputs[prefix] = {
            "full input": loader(rows, full),
            "no observations": loader(rows, hypotheses),
            "observations of another story": loader(
                with_other_observations(rows), full
            ),
        }

    results = []
    for checkpoint in args.checkpoints:
        name = Path(checkpoint).parent.name.split("-", 1)[1]
        model = ARTModule.load_from_checkpoint(checkpoint).to("cuda").eval()
        for prefix, loaders in inputs.items():
            for kind, batches in loaders.items():
                logits, labels = predict(model, batches)
                accuracy = (logits.argmax(-1) == labels).float().mean().item()
                results.append(
                    {"run": name, "split": prefix, "input": kind, "acc": accuracy}
                )
        print(f"{name} done")

    df = pd.DataFrame(results)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "perturbation.csv", index=False)
    df["group"] = df["run"].str.rsplit("-seed", n=1).str[0]
    table = df.pivot_table(
        index=["group", "input"], columns="split", values="acc", aggfunc=["mean", "std"]
    )
    print((table * 100).round(1).to_string())


if __name__ == "__main__":
    main()
