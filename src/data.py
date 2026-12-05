"""The data: the tables, the folds, the resized copies, and the photographs as the network sees them.

Anything that touches pixels lives here and nowhere else. If training and
prediction prepared an image in two slightly different ways, the difference
would not show in the validation score and would show on the leaderboard.
"""
from __future__ import annotations

import hashlib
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


def soft_table(cfg: dict) -> tuple[pd.DataFrame, dict] | None:
    """The teachers' out-of-fold predictions for every training photograph, or None.

    Only when the config has a `soft_target` section:

        soft_target:
          teachers: [models/a, models/b]   # each with exactly four *_val.csv (one per fold)
          alpha: 0.5                       # weight of the real label: target = alpha*y + (1-alpha)*t

    Returns (table, files): the table has image_id and `teacher` (the mean
    `pred` of the teachers), one row per photograph of train.csv; `files` maps
    every *_val.csv read to its sha256, for the checkpoint. Out-of-fold only:
    a teacher's prediction for a photograph comes from the fold run that did
    not train on it. In-sample predictions would be close to the label and
    change nothing. Stops if a teacher does not cover every training
    photograph exactly once, or if its labels differ from train.csv.
    """
    s = cfg.get("soft_target")
    if not s:
        return None
    alpha = float(s["alpha"])
    if not 0 <= alpha <= 1:
        raise SystemExit(f"soft_target.alpha {alpha} is outside [0, 1]")
    labels = train_table(cfg)[["image_id", TARGET]]
    preds, files = [], {}
    for t in s["teachers"]:
        found = sorted(Path(t).glob("*_val.csv"))
        if len(found) != 4:
            raise SystemExit(f"{t}: expected four *_val.csv files, found {len(found)}")
        df = pd.concat([pd.read_csv(f)[["image_id", TARGET, "pred"]] for f in found], ignore_index=True)
        if df["image_id"].duplicated().any() or set(df["image_id"]) != set(labels["image_id"]):
            raise SystemExit(f"{t}: its *_val.csv files do not cover every training photograph exactly once")
        df = labels.merge(df, on="image_id", suffixes=("", "_teacher"))
        if not np.allclose(df[TARGET], df[f"{TARGET}_teacher"], atol=1e-6):
            raise SystemExit(f"{t}: the labels in its *_val.csv files differ from train.csv")
        if not (np.isfinite(df["pred"]).all() and df["pred"].between(0, 1).all()):
            raise SystemExit(f"{t}: predictions not finite or outside [0, 1]")
        preds.append(df["pred"].to_numpy())
        for f in found:
            files[f.as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    out = labels[["image_id"]].copy()
    out["teacher"] = np.mean(preds, axis=0)
    return out, files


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

NATIVE = "native"   # data.cache_size: read the released photographs themselves, no resized copy


def cache_path(cfg: dict, split: str, image_id: str) -> Path:
    """Where the loader reads photograph `image_id` of `split` ('train' or 'test').

    `data.cache_size` an int (every config before full resolution): the copy
    that prepare.py resized to that long side, in data.work. 'native': the
    released photograph in data.raw itself (long side 2048 px), so nothing is
    resized or JPEG-compressed a second time before letterbox.
    """
    if cfg["data"]["cache_size"] == NATIVE:
        return Path(cfg["data"]["raw"]) / split / f"{image_id}.jpg"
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


def canvas_shape(size) -> tuple[int, int]:
    """`data.image_size` as (height, width): an int is a square (every config before
    the aspect-preserving canvas), a [height, width] pair a rectangle."""
    if isinstance(size, (int, np.integer)):
        return int(size), int(size)
    h, w = (int(v) for v in size)
    if h < 1 or w < 1:
        raise ValueError(f"data.image_size must be positive, got {size!r}")
    return h, w


def size_tag(size) -> str:
    """`data.image_size` in run names: '1024' for a square, as before, '1184x896' for [1184, 896]."""
    h, w = canvas_shape(size)
    return str(h) if isinstance(size, (int, np.integer)) else f"{h}x{w}"


def letterbox(path: Path, size, channels: int = 1) -> np.ndarray:
    """The photograph as uint8 (H, W) grey or (H, W, 3) RGB, centred on mid-grey.

    `size` is an int (a size x size square, the long side scaled to `size`) or
    a [height, width] pair (data.canvas_shape). On a non-square canvas a
    photograph whose orientation differs from the canvas's (a landscape photo
    on a portrait canvas) is first turned 90 degrees clockwise, always the same
    way, so its long side lies along the canvas's long side; it is then
    scaled as large as fits. The turn moves pixels without changing sharpness,
    noise or exposure, depends on this image only, and happens identically for
    training and test photographs. A square canvas never turns anything: the
    path every earlier config ran.

    Area averaging when shrinking, so that fine blur survives the resize as
    well as it can; that blur is what the label is mostly about. Grey by
    default, as in labs 3 and 4; `channels=3` keeps the colour of the cache.
    """
    if channels == 3:
        im = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    else:
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if isinstance(size, (int, np.integer)):         # square: exactly the original code
        size = int(size)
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
    H, W = canvas_shape(size)
    h, w = im.shape[:2]
    if H != W and h != w and (h > w) != (H > W):
        im = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE)
        h, w = im.shape[:2]
    s = min(H / h, W / w)
    if s != 1.0:
        im = cv2.resize(im, (min(W, round(w * s)), min(H, round(h * s))),
                        interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        h, w = im.shape[:2]
    out = np.full((H, W) + im.shape[2:], GREY, np.uint8)
    top, left = (H - h) // 2, (W - w) // 2
    out[top:top + h, left:left + w] = im
    return out


class Photos(Dataset):
    """Photographs from the resize cache, letterboxed, as float tensors (channels, H, W) in [0, 1].

    `size` is data.image_size: an int (a square) or [height, width] (letterbox).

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
        self.height, self.width = canvas_shape(size)   # an int size: a square, as before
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
                x = pad[dy:dy + self.height, dx:dx + self.width]
        x = np.ascontiguousarray(x)
        x = torch.from_numpy(x[None] if x.ndim == 2 else x.transpose(2, 0, 1).copy()).float().div_(255)
        y = torch.tensor(self.targets[i]) if self.targets is not None else torch.tensor(float("nan"))
        if self.weights is not None:
            return x, y, torch.tensor(self.weights[i]), torch.tensor(self.pseudo[i])
        return x, y


def worker_init(worker_id: int) -> None:
    # each DataLoader worker gets its own numpy stream, derived from torch's seed
    np.random.seed(torch.initial_seed() % 2**32)
