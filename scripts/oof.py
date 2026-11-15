"""Pool the four fold runs' validation files into one out-of-fold RMSE.

    python scripts/oof.py models/reference

Each fold run wrote a *_val.csv: its predictions for the photographs it did
not train on. The four files are stacked into one table, the rows with
eval_ok == 1 are kept, and one RMSE is taken over all of them. Not the mean
of the four fold RMSEs: the folds differ in size.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(df: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((df["pred"] - df["usability"]) ** 2)))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/oof.py models/<name>")
    files = sorted(Path(sys.argv[1]).glob("*_val.csv"))
    if len(files) != 4:
        sys.exit(f"error: expected four *_val.csv files in {sys.argv[1]}, found {len(files)}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["eval_ok"] == 1]
        print(f"{f.name}: RMSE {rmse(df):.4f} on {len(df)}")
        frames.append(df)
    pooled = pd.concat(frames, ignore_index=True)
    print(f"out-of-fold RMSE {rmse(pooled):.4f} on {len(pooled)} photographs")


if __name__ == "__main__":
    main()
