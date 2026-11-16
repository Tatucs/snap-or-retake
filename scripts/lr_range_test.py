"""The learning-rate range test (lab 4, extra E2) on this repository's network.

    python scripts/lr_range_test.py --config configs/my_try.yaml --fold 0 --out models/my_try

Defaults differ from lab 4 (100 steps, smoothing 0.9) for a reason measured on
this repository: the loss is a bounded MSE that falls only from about 0.05 to
0.03 in a whole 12-epoch run, while one batch's loss varies by about 0.015. With
100 steps and light smoothing the curve is flat noise and the "bottom" is the
luckiest batch. 400 steps (about 9 epochs, 3 minutes on a GPU) with smoothing
0.98 show the shape: the reference config bottoms out near 2e-3 to 4e-3 and
rises from about 3e-2. The first 10% of the steps, while the moving average
settles, are left out of the minimum, and a warning is printed when the bottom
is not clearly below the starting loss.

The learning rate rises exponentially from --lr-min to --lr-max, one batch per
step, and the loss is recorded. The loss falls once the rate is large enough
to learn and rises once it is too large; the test stops if it explodes. The
minimum itself is already at the edge of instability, so the suggestion printed
at the end is a point well inside the steep descent, 3x below the rate at the
bottom of the smoothed curve (L5; docs/practical_training_guide.md). It is the peak `train.lr` of the config (the value after
warmup); confirm it with the out-of-fold RMSE of two or three candidates.

Data, network, loss, AdamW groups, mixed precision and gradient clipping are
those of src/train.py (the same helpers), and every setting comes from the
config. Only the training folds of --fold are used, never the held-out fold.

Writes into --out: lr_range_fold<k>.csv (lr, loss, smoothed per step) and
lr_range_fold<k>.png (the curve). Logged to W&B in the --out folder's group
with job_type lr_range_test. Nothing it writes matches *_val.csv or *_fold?_*.pt,
so oof.py and src.predict are not affected. Rerun it when you change the batch
size, the image size, the weight decay or the network.

--micro-batch N accumulates gradients exactly as src/train.py does: one step is
still one config batch, built from batch_size / N micro-batches whose losses
are divided by their number. Use the same value as the training run, because
BatchNorm sees the micro-batches.

With train.backbone_lr in the config, the swept rate is the head's and the
backbone moves with it at the config's ratio backbone_lr / lr, so the
suggestion is again the peak train.lr; scale backbone_lr by the same factor.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src import tracking  # noqa: E402
from src.config import autocast, device, load_config, seed_everything  # noqa: E402
from src.loss import loss_fn  # noqa: E402
from src.optim import param_groups  # noqa: E402
from src.train import build_network, make_loader, split_folds  # noqa: E402


# L5: "about 3x below the minimum (e.g. minimum near 3e-3, choose 1e-3)".
BELOW_MIN = 3.0


def range_test(cfg: dict, fold: str, lr_min: float, lr_max: float, steps: int,
               beta: float = 0.98, micro: int | None = None) -> tuple[pd.DataFrame, float]:
    """Run the test; returns the curve and the suggested learning rate (the smoothed minimum's / BELOW_MIN)."""
    t = cfg["train"]
    micro = micro or t["batch_size"]
    accum = t["batch_size"] // micro
    seed_everything(cfg["seed"])
    tr, _ = split_folds(cfg, fold)
    train_dl = make_loader(cfg, tr, augment=True, batch_size=micro)
    # Steps per epoch as in src/train.py: full batches only, leftover
    # micro-batches of a pass are dropped.
    per_epoch = len(tr) // t["batch_size"]
    dev = device()
    model = build_network(cfg, tr, dev)
    # The swept rate is the head's (train.lr); the backbone keeps the config's
    # ratio train.backbone_lr / train.lr (1 when the key is missing).
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], t["lr"], t.get("backbone_lr")),
                            lr=t["lr"])
    scale = {id(g): g["lr"] / t["lr"] for g in opt.param_groups}
    print(f"range test: {len(tr)} training photographs, {per_epoch} batches per epoch, "
          f"lr {lr_min:.0e} -> {lr_max:.0e} in {steps} steps")
    if accum > 1:
        print(f"gradient accumulation: {accum} micro-batches of {micro} per step")

    rows, smooth, best = [], 0.0, float("inf")
    batches, in_epoch = iter(train_dl), 0
    model.train()
    for i in range(steps):
        lr = lr_min * (lr_max / lr_min) ** (i / (steps - 1))
        for g in opt.param_groups:
            g["lr"] = lr * scale[id(g)]
        if in_epoch == per_epoch:                   # more steps than one epoch: start a new pass
            batches, in_epoch = iter(train_dl), 0
        in_epoch += 1
        # The same step as src/train.py: forward under autocast, loss in full
        # precision, each micro-batch's loss divided by `accum` so that the
        # summed gradient is the batch mean, clip at norm 1.
        opt.zero_grad(set_to_none=True)
        value = 0.0
        for _ in range(accum):
            x, y = next(batches)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with autocast(dev, t["amp"]):
                logit = model(x)
            loss = loss_fn(logit, y)
            (loss / accum).backward()
            value += loss.item() / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        # Exponential moving average with bias correction, as in lab 4.
        smooth = beta * smooth + (1 - beta) * value
        s = smooth / (1 - beta ** (i + 1))
        rows.append({"step": i, "lr": lr, "loss": value, "smoothed": s})
        tracking.log({"lr": lr, "loss": value, "smoothed": s}, step=i)
        best = min(best, s)
        if not math.isfinite(s) or s > 4 * best:
            print(f"  stopped at step {i}: the loss exploded at lr {lr:.1e}")
            break
    curve = pd.DataFrame(rows)
    # The minimum leaves out the first 10% of the steps, where the average
    # still rests on a handful of batches.
    settled = curve.iloc[max(1, len(curve) // 10):] if len(curve) > 10 else curve
    i_min = settled["smoothed"].idxmin()
    start = float(settled["smoothed"].iloc[:max(1, len(settled) // 10)].median())
    bottom = float(curve.loc[i_min, "smoothed"])
    print(f"  smoothed loss: {start:.4f} at the start, lowest {bottom:.4f} at lr {curve.loc[i_min, 'lr']:.1e}")
    if bottom > 0.95 * start:
        print("  WARNING: the curve is nearly flat (lowest < 5% below the start): the suggestion is noise. "
              "Try more --steps or a larger --smooth.")
    return curve, float(curve.loc[i_min, "lr"] / BELOW_MIN)


def plot(curve: pd.DataFrame, suggestion: float, config_lr: float, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.semilogx(curve["lr"], curve["loss"], color="0.75", lw=0.8, label="loss")
    ax.semilogx(curve["lr"], curve["smoothed"], color="C0", label="smoothed")
    ax.axvline(suggestion, color="C3", ls="--", label=f"suggested {suggestion:.1e}")
    ax.axvline(config_lr, color="0.4", ls=":", label=f"config {config_lr:.1e}")
    ax.set(xlabel="learning rate", ylabel="loss (MSE)", title=title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Learning-rate range test on a config")
    ap.add_argument("--config", default=None)
    ap.add_argument("--fold", default="0", help="trains on the other folds; a fold number or 'all'")
    ap.add_argument("--out", default="models/reference")
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--lr-max", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--smooth", type=float, default=0.98, help="moving-average factor of the loss")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="accumulate gradients over micro-batches of this size, as in src/train.py "
                         "(default: no accumulation)")
    a = ap.parse_args()

    cfg = load_config(a.config) if a.config else load_config()
    bs = cfg["train"]["batch_size"]
    if a.micro_batch is not None and (a.micro_batch < 1 or bs % a.micro_batch):
        ap.error(f"--micro-batch {a.micro_batch} must be a positive divisor of batch_size {bs}")
    cfg["train"]["micro_batch"] = a.micro_batch or bs
    out = Path(a.out)
    name = f"lr_range_fold{a.fold}"
    # W&B before the seed is set, as in src/train.py.
    tracking.start({**cfg, "fold": a.fold, "out": a.out, "config_file": a.config,
                    "lr_min": a.lr_min, "lr_max": a.lr_max, "steps": a.steps, "smooth": a.smooth},
                   f"{out.name}/{name}", group=out.name, job_type="lr_range_test")
    curve, suggestion = range_test(cfg, a.fold, a.lr_min, a.lr_max, a.steps, a.smooth, a.micro_batch)

    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / f"{name}.csv", index=False)
    config_lr = cfg["train"]["lr"]
    plot(curve, suggestion, config_lr, out / f"{name}.png", f"{out.name}: range test, fold {a.fold}")
    tracking.finish({"suggested_lr": suggestion, "min_smoothed_loss": float(curve["smoothed"].min())})
    print(f"suggested lr {suggestion:.1e} (config: {config_lr:.1e})")
    print(f"-> {out / (name + '.csv')}, {out / (name + '.png')}")


if __name__ == "__main__":
    main()
