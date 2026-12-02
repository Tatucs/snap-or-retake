"""Pseudo-labels for the test photographs, from the fold checkpoints of one or more teachers.

    python scripts/pseudo_label.py --config configs/convnext_tiny_avgmaxattn_pseudoens.yaml

The config's `pseudo` section names the teachers (model folders with four fold
checkpoints each) and the folder the labels go to:

    pseudo:
      labels: data/work/pseudo/ens22_23_24
      teachers: [models/a, models/b]
      weight: 1.0            # used by train.py, not here

Written into `labels`:
  fold0.csv .. fold3.csv  the mean prediction of the teachers' fold-k checkpoints
                          (columns image_id, usability, then one per teacher);
  foldall.csv             the mean of the four fold files, for a `--fold all` student;
  manifest.json           the teachers, every checkpoint with its sha256, and the settings.

Why one file per fold: the fold-k student validates on fold k, so its labels
must come from teachers that never saw fold k, and that is exactly the fold-k
checkpoint of each teacher. Labels from all four fold models would carry fold
k's true labels into the fold-k student and flatter its score.

Unlabelled test photographs may be used during training (RULES.md, "What you
may use for training"); prediction stays one image in, one prediction out.
An existing labels folder is never overwritten (--force does), so a student
always trains on the labels its manifest describes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import TARGET, Photos, cache_path, channels, test_table
from src.evaluate import predict
from src.model import load_checkpoint

FOLDS = (0, 1, 2, 3)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fold_checkpoint(teacher: Path, k: int) -> Path:
    """The single fold-k checkpoint of a teacher folder (exactly one, or stop)."""
    found = sorted(teacher.glob(f"*_fold{k}_*.pt"))
    if len(found) != 1:
        sys.exit(f"{teacher}: expected exactly one *_fold{k}_*.pt, found {[p.name for p in found]}")
    return found[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="Pseudo-label the test photographs with fold-k teachers")
    ap.add_argument("--config", required=True, help="a student config with a `pseudo` section")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="overwrite an existing labels folder")
    a = ap.parse_args()

    cfg = load_config(a.config)
    p = cfg.get("pseudo")
    if not p:
        sys.exit(f"{a.config} has no `pseudo` section")
    out = Path(p["labels"])
    teachers = [Path(t) for t in p["teachers"]]
    if (out / "manifest.json").exists() and not a.force:
        sys.exit(f"{out} already has labels (manifest.json); pass --force to overwrite")

    # Every checkpoint first, so a missing one stops the run before any GPU time.
    ckpts = {k: [fold_checkpoint(t, k) for t in teachers] for k in FOLDS}
    sub = test_table(cfg)
    names = [t.name for t in teachers]
    if len(set(names)) != len(names):
        sys.exit(f"teacher folder names must differ: {names}")

    out.mkdir(parents=True, exist_ok=True)
    manifest = {"config": a.config, "teachers": [str(t.as_posix()) for t in teachers],
                "batch_size": a.batch_size, "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "folds": {}}
    folds = []
    for k in FOLDS:
        res = sub[["image_id"]].copy()
        manifest["folds"][str(k)] = []
        for name, ck in zip(names, ckpts[k], strict=True):
            saved_fold = torch.load(ck, map_location="cpu", weights_only=False).get("fold")
            if str(saved_fold) != str(k):              # train.py stores --fold in the checkpoint
                sys.exit(f"{ck}: trained as fold {saved_fold}, expected {k}")
            model, tcfg = load_checkpoint(ck)
            if not test_table(tcfg)["image_id"].equals(sub["image_id"]):
                sys.exit(f"{ck}: its sample_submission order differs from the student's")
            paths = [cache_path(tcfg, "test", i) for i in sub["image_id"]]
            missing = [q for q in paths if not q.exists()]
            if missing:
                sys.exit(f"{len(missing)} test photographs are not resized yet; run python -m src.prepare first")
            dl = DataLoader(Photos(paths, size=tcfg["data"]["image_size"], channels=channels(tcfg)),
                            batch_size=a.batch_size, num_workers=a.workers)
            res[name] = predict(model, dl, tcfg["train"]["amp"]).astype(np.float64)
            manifest["folds"][str(k)].append({"teacher": name, "checkpoint": ck.as_posix(),
                                              "sha256": sha256(ck)})
            print(f"fold {k} {ck}: mean {res[name].mean():.4f}, sd {res[name].std():.4f}", flush=True)
            del model
            torch.cuda.empty_cache()
        res.insert(1, TARGET, res[names].mean(axis=1))
        if not np.isfinite(res[TARGET]).all() or res[TARGET].min() < 0 or res[TARGET].max() > 1:
            sys.exit(f"fold {k}: labels not finite or outside [0, 1]")
        res.to_csv(out / f"fold{k}.csv", index=False)
        folds.append(res[TARGET].to_numpy())
        print(f"fold {k}: {len(res)} labels, mean {res[TARGET].mean():.4f}, sd {res[TARGET].std():.4f}")

    sub[TARGET] = np.mean(folds, axis=0)
    sub.to_csv(out / "foldall.csv", index=False)
    corr = np.corrcoef(folds)
    print(f"fold all: mean {sub[TARGET].mean():.4f}; correlation between fold labels "
          f"{corr[np.triu_indices(len(FOLDS), 1)].min():.3f} to {corr[np.triu_indices(len(FOLDS), 1)].max():.3f}")
    # The manifest last: its presence means every file above is complete.
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
