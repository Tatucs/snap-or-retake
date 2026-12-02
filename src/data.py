"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

TARGET = "usability"
GREY = 128


# ------------------------------------------------------------------ tables

def train_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "train.csv")


def test_table(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(Path(cfg["data"]["raw"]) / "sample_submission.csv")[["image_id"]]


def pseudo_table(cfg: dict, fold: str) -> pd.DataFrame | None:
    """The pseudo-labelled test photographs of one run (image_id, usability), or None.

    Only when the config has a `pseudo` section. The labels of fold k come from
    the teachers' fold-k checkpoints (scripts/pseudo_label.py), which never saw
    fold k; `fold` 'all' reads foldall.csv. Stops if the labels folder was made
    from other teachers than the config names, or if a file is incomplete.
    """
    p = cfg.get("pseudo")
    if not p:
        return None
    d = Path(p["labels"])
    man = d / "manifest.json"
    if not man.exists():
        raise SystemExit(f"{man} is missing: run scripts/pseudo_label.py --config <this config> first")
    made_from = json.loads(man.read_text(encoding="utf-8"))["teachers"]
    wanted = [Path(t).as_posix() for t in p["teachers"]]
    if made_from != wanted:
        raise SystemExit(f"{d} was made from {made_from}, the config names {wanted}")
    df = pd.read_csv(d / f"fold{fold}.csv")[["image_id", TARGET]]
    ids = test_table(cfg)["image_id"]
    if not df["image_id"].equals(ids):
        raise SystemExit(f"{d / f'fold{fold}.csv'}: image_ids differ from sample_submission.csv")
    y = df[TARGET].to_numpy()
    if not (np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1):
        raise SystemExit(f"{d / f'fold{fold}.csv'}: labels not finite or outside [0, 1]")
    return df


def assign_folds(df: pd.DataFrame, column: str, n_folds: int) -> np.ndarray:
    """A fold number per row; every unit of `column` lands whole in one fold.

    Units are dealt largest first to the fold with the fewest photographs so
    far, which keeps the folds close in size. Deterministic: the same table
    gives the same folds on every machine.
    """
    sizes = df[column].value_counts().sort_index()
    order = sorted(sizes.index, key=lambda u: (-sizes[u], u))
    load, fold_of = [0] * n_folds, {}
    for u in order:
        k = int(np.argmin(load))
        fold_of[u] = k
        load[k] += sizes[u]
    return df[column].map(fold_of).to_numpy()


# ------------------------------------------------------------------ images

def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    return Path(cfg["data"]["work"]) / f"{split}_{cfg['data']['cache_size']}" / f"{image_id}.jpg"


def resize_photo(src: Path, dst: Path, size: int) -> None:
    """Long side to `size` px, aspect kept. Used for training and test photographs alike."""
    im = Image.open(src)
    im.draft("RGB", (size, size))          # decode the JPEG at 1/2 or 1/4 scale when that is enough
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=95)


def channels(cfg: dict) -> int:
    """1 (grey, every config before step 16) or 3 (RGB): `data.channels`, missing means 1."""
    c = int(cfg["data"].get("channels", 1))
    if c not in (1, 3):
        raise ValueError(f"data.channels must be 1 or 3, got {c}")
    return c


def letterbox(path: Path, size: int, channels: int = 1) -> np.ndarray:
    """The photograph as uint8 (size, size) grey or (size, size, 3) RGB, long side scaled
    to `size`, centred on mid-grey.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey by
    default, as in labs 3 and 4; `channels=3` keeps the colour of the cache.
    """
    if channels == 3:
        im = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = im.shape[:2]
    s = size / max(h, w)
    if s != 1.0:
        im = cv2.resize(im, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    out = np.full((size, size) + im.shape[2:], GREY, np.uint8)
    top, left = (size - h) // 2, (size - w) // 2
    out[top:top + h, left:left + w] = im
    return out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (channels, size, size) in [0, 1].

    With `augment`, each photograph is mirrored left-right with probability
    1/2 and shifted by up to `max_shift` px (lab 4's "safe" augmentation).
    `vflip` adds an up-down mirror with probability 1/2 as well (together with
    the left-right one this includes the 180 degree rotation); a mirror moves
    the pixels without changing their sharpness, noise or exposure.
    Nothing else: brightness, contrast and blur are what the label measures,
    so changing them would make a training example with the wrong label.
    """

    def __init__(self, paths, targets=None, size: int = 768, augment: bool = False,
                 max_shift: int = 16, channels: int = 1, vflip: bool = False, weights=None,
                 pseudo=None):
        self.paths = list(paths)
        self.channels = channels
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.size, self.augment, self.max_shift, self.vflip = size, augment, max_shift, vflip
        # `weights` (optional, one per photograph): the loss weight, returned as a
        # third item, and `pseudo` (with weights only; missing means all False):
        # 1 for a pseudo-labelled test photograph, 0 for a labelled one, returned
        # as a fourth, so train.py can report the two kinds apart (the weight
        # cannot tell them apart when pseudo.weight is 1). Missing weights:
        # (x, y) only, as every run before pseudo-labelling.
        self.weights = None if weights is None else np.asarray(weights, np.float32)
        if self.weights is not None and len(self.weights) != len(self.paths):
            raise ValueError(f"{len(self.weights)} weights for {len(self.paths)} photographs")
        if pseudo is not None and self.weights is None:
            raise ValueError("pseudo flags need weights")
        self.pseudo = (None if self.weights is None else
                       np.zeros(len(self.paths), np.float32) if pseudo is None else np.asarray(pseudo, np.float32))
        if self.pseudo is not None and len(self.pseudo) != len(self.paths):
            raise ValueError(f"{len(self.pseudo)} pseudo flags for {len(self.paths)} photographs")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        x = letterbox(self.paths[i], self.size, self.channels)
        if self.augment:
            if np.random.rand() < 0.5:
                x = x[:, ::-1]
            if self.vflip and np.random.rand() < 0.5:
                x = x[::-1]
            s = self.max_shift
            if s:
                pad = np.pad(x, ((s, s), (s, s)) + ((0, 0),) * (x.ndim - 2), constant_values=GREY)
                dy, dx = np.random.randint(0, 2 * s + 1, size=2)
                x = pad[dy:dy + self.size, dx:dx + self.size]
        x = np.ascontiguousarray(x)
        x = torch.from_numpy(x[None] if x.ndim == 2 else x.transpose(2, 0, 1).copy()).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        if self.weights is not None:
            return x, y, torch.tensor(self.weights[i]), torch.tensor(self.pseudo[i])
        return x, y


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
