"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config and fixes the random seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader, and the RMSE
"""
from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import tracking
from src.config import autocast, device, load_config, seed_everything
from src.data import (TARGET, Photos, assign_folds, cache_path, channels, pseudo_table, size_tag,
                      soft_table, train_table, worker_init)
from src.evaluate import predict, rmse
from src.loss import LOSSES, loss_fn, to_prediction
from src.model import build_model
from src.optim import lr_at, param_groups


def ema_of(model: torch.nn.Module, decay: float) -> torch.optim.swa_utils.AveragedModel:
    """A shadow copy of `model` whose weights are an exponential moving average of its weights.

    After every optimiser step: ema = d * ema + (1 - d) * live. The copy gets
    no gradients and is never trained; it is the one validated and saved.
    `d` ramps up as min(decay, (1 + n) / (10 + n)) over the n updates so far,
    so the first steps (still near the pretrained weights) are forgotten
    quickly instead of dominating a short run. Buffers (the input statistics)
    are carried along; ConvNeXt has no BatchNorm to average.
    """
    def avg(ema_p, live_p, n):
        n = float(n)
        d = min(decay, (1 + n) / (10 + n))
        return ema_p * d + live_p * (1 - d)

    return torch.optim.swa_utils.AveragedModel(model, avg_fn=avg, use_buffers=True)


def pixel_stats(ds: Photos, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


# Steps 2-4 of a run, shared with scripts/lr_range_test.py so the range test
# measures exactly the data, network and optimiser groups that training uses.
# Call them after seed_everything and in this order (folds, loader, network):
# that order fixes which random numbers each step draws.

def split_folds(cfg: dict, fold: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The training and validation rows of one run: `fold` is a fold number or 'all'.

    Every unit of `group_strict` lands whole in one fold, so no page and no
    layout is on both sides of the split. The assignment is deterministic: the
    same train.csv gives the same folds on every machine, which is what makes
    fold scores comparable between your runs.
    """
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if fold == "all":
        return df, df.iloc[:0]                      # everything trains, nothing validates
    k = int(fold)
    return df[df["fold"] != k], df[df["fold"] == k]


def make_loader(cfg: dict, rows: pd.DataFrame, augment: bool,
                batch_size: int | None = None, pseudo: pd.DataFrame | None = None) -> DataLoader:
    """A loader over the 1024 px copies written by prepare.py (run it first).

    The photographs are letterboxed to image_size (a grey square, or an
    [H, W] canvas: data.letterbox). Only the
    training loader augments and shuffles; it also drops the last, smaller
    batch, so that every step's gradient is averaged over the same number of
    photographs. The generator seeds the shuffling, worker_init the
    augmentation in each worker process. `batch_size` overrides the config's,
    for micro-batches (gradient accumulation); the shuffled order does not
    depend on it, so the photographs arrive in the same sequence either way.
    `pseudo` (optional, data.pseudo_table): test photographs with teacher
    labels, appended after `rows`; every photograph then also carries its loss
    weight (1 for a labelled one, pseudo.weight for a test one) and a 0/1
    pseudo flag. Without it the
    loader is exactly the one every earlier run used.
    """
    d, t = cfg["data"], cfg["train"]
    paths = [cache_path(cfg, "train", i) for i in rows["image_id"]]
    targets, weights, flags = rows[TARGET].to_numpy(), None, None
    if pseudo is not None:
        paths += [cache_path(cfg, "test", i) for i in pseudo["image_id"]]
        targets = np.concatenate([targets, pseudo[TARGET].to_numpy()])
        weights = np.concatenate([np.ones(len(rows)), np.full(len(pseudo), float(cfg["pseudo"]["weight"]))])
        flags = np.concatenate([np.zeros(len(rows)), np.ones(len(pseudo))])
    ds = Photos(paths, targets,
                size=d["image_size"], augment=augment, max_shift=t["max_shift"],
                channels=channels(cfg), vflip=bool(t.get("vflip", False)),   # missing: no up-down mirror
                weights=weights, pseudo=flags)
    g = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(ds, batch_size=batch_size or t["batch_size"], shuffle=augment, drop_last=augment,
                      num_workers=t["num_workers"], pin_memory=True, generator=g,
                      worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)


def build_network(cfg: dict, tr: pd.DataFrame, dev: torch.device) -> torch.nn.Module:
    """The untrained network for training rows `tr`, on device `dev`.

    `prior` sets the output bias so that the untrained network already predicts
    the training mean. The input statistics are measured on the training
    photographs of this run only (never on the validation fold) and stored
    inside the model, so they travel with the checkpoint and predict.py
    applies exactly the same standardisation.
    """
    model = build_model(cfg, prior=float(tr[TARGET].mean()))
    if not getattr(model, "fixed_input_stats", False):   # pretrained nets keep the ImageNet stats
        mean, std = pixel_stats(Photos([cache_path(cfg, "train", i) for i in tr["image_id"]],
                                       size=cfg["data"]["image_size"], channels=channels(cfg)))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    return model.to(dev)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the reference model")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="split each batch into micro-batches of this size and accumulate "
                         "their gradients, for a GPU too small for the whole batch "
                         "(default: no accumulation)")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed exists only to measure how much the score moves
    # between seeds (a rerun with another seed is not an experiment step).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    d, t = cfg["data"], cfg["train"]
    # Gradient accumulation is a hardware choice, not an experiment setting:
    # the config's batch_size stays the effective batch, and the optimiser
    # makes the same steps on the same photographs. The one difference is that
    # BatchNorm sees micro-batches, so the size used is stored with the run.
    micro = t["batch_size"] if a.micro_batch is None else a.micro_batch
    if micro < 1 or t["batch_size"] % micro:
        ap.error(f"--micro-batch {micro} must be a positive divisor of batch_size {t['batch_size']}")
    accum = t["batch_size"] // micro
    t["micro_batch"] = micro
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    arch = cfg["model"].get("arch", "smallcnn")
    # size_tag: "1024" for a square (the names of every earlier run), "1184x896" for [H, W]
    name = f"{arch}_{size_tag(d['image_size'])}_fold{a.fold}_seed{cfg['seed']}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    # The W&B run name is prefixed with the --out folder (e.g. lr1e-3/smallcnn_768_fold0_seed42),
    # so runs of different experiments are told apart; the files on disk keep `name`.
    tracking.start({**cfg, "fold": a.fold, "out": a.out, "config_file": a.config},
                   f"{Path(a.out).name}/{name}", group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds (split_folds): grouped by `group_strict`, deterministic.
    tr, va = split_folds(cfg, a.fold)
    print(f"{name}: {len(tr)} training photographs, {len(va)} validation")

    # --- 3. Data loaders (make_loader): only the training loader augments,
    # shuffles and drops the last, smaller batch.
    # A `pseudo` section in the config (optional, missing means off) adds the
    # test photographs with the fold-k teachers' labels to the training loader
    # only; validation, the output bias and the input statistics stay on the
    # labelled photographs of this run.
    pseudo = pseudo_table(cfg, a.fold)
    if pseudo is not None:
        missing = [i for i in pseudo["image_id"] if not cache_path(cfg, "test", i).exists()]
        if missing:
            raise SystemExit(f"{len(missing)} test photographs are not resized yet; run python -m src.prepare first")
        print(f"pseudo-labels: {len(pseudo)} test photographs from {cfg['pseudo']['labels']}, "
              f"weight {float(cfg['pseudo']['weight'])}, mean label {pseudo[TARGET].mean():.4f}")
    # A `soft_target` section (optional, missing means off) blends every
    # training photograph's label with the teachers' out-of-fold prediction:
    # target = alpha * y + (1 - alpha) * t (distillation). Only the training
    # loader gets the blend; validation, the output bias and the input
    # statistics keep the real labels.
    soft = soft_table(cfg)
    fit = tr
    if soft is not None:
        alpha = float(cfg["soft_target"]["alpha"])
        fit = tr.merge(soft[0], on="image_id", how="left", validate="one_to_one")
        fit[TARGET] = alpha * fit[TARGET] + (1 - alpha) * fit["teacher"]
        print(f"soft targets: alpha {alpha} on the label, teachers {cfg['soft_target']['teachers']}; "
              f"teacher RMSE vs label {rmse(tr[TARGET], fit['teacher']):.4f}, mean target {fit[TARGET].mean():.4f}")
    train_dl = make_loader(cfg, fit, augment=True, batch_size=micro, pseudo=pseudo)
    val_dl = make_loader(cfg, va, augment=False, batch_size=micro) if len(va) else None
    # Optimiser steps per epoch: as many full batches as without accumulation
    # (the leftover micro-batches of an epoch are dropped, as the last batch was).
    # Without pseudo-labels the dataset is exactly `tr`.
    steps = len(train_dl.dataset) // t["batch_size"]
    if accum > 1:
        print(f"gradient accumulation: {accum} micro-batches of {micro} per step")

    # --- 4. The network (build_network): output bias at the training mean,
    # input statistics from this run's training photographs only.
    dev = device()
    model = build_network(cfg, tr, dev)

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; the
    # scheduler is stepped after every optimiser step, so `total` counts
    # steps (full batches), whatever the micro-batch size.
    # train.lr is the head's peak rate; train.backbone_lr (optional, missing
    # means the same as train.lr) is the backbone's (L6 parameter groups).
    # train.layer_decay (optional, missing means off): layer-wise decay of the
    # backbone rate, stem lowest (src/optim.py). train.attn_head_lr (optional,
    # missing means false): the attention pooling's conv trains at train.lr.
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], t["lr"], t.get("backbone_lr"),
                                         t.get("layer_decay"), bool(t.get("attn_head_lr", False))),
                            lr=t["lr"])
    if t.get("backbone_lr") is not None:
        print(f"learning rates: head {t['lr']:.1e}, backbone {t['backbone_lr']:.1e}")
    if t.get("layer_decay") is not None:
        print("layer-wise rates: " + ", ".join(f"{g['name']} {g['lr']:.2e}" for g in opt.param_groups
                                                if not g["name"].endswith("_no_decay")))
    total = t["epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))
    # train.ema (optional, missing means off): the decay of a weight EMA. The
    # EMA copy, not the live network, is validated each epoch and saved.
    ema = ema_of(model, float(t["ema"])) if t.get("ema") else None
    if ema is not None:
        print(f"weight EMA: decay {float(t['ema'])}")
    net = ema.module if ema is not None else model   # the network that is validated and saved

    # train.loss (optional, missing means mse): src/loss.py.
    kind = t.get("loss", "mse")
    if kind not in LOSSES:
        raise SystemExit(f"train.loss {kind!r}: expected one of {LOSSES}")
    if kind != "mse":
        print(f"loss: {kind}")
    # The loss value is not the squared error for every run: then train_rmse
    # is summed from the squared errors (as with pseudo-labels).
    track = pseudo is not None or kind != "mse"

    log = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()                               # BatchNorm uses batch statistics
        start, losses = time.time(), []
        # With pseudo-labels: summed squared errors and counts, [labelled, pseudo]
        sq_err, counts = torch.zeros(2, device=dev), torch.zeros(2, device=dev)
        micro_batches = itertools.islice(train_dl, steps * accum)
        for i, batch in enumerate(micro_batches):
            x, y = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
            # the loss weights and pseudo flags, only when pseudo-labelled photographs are mixed in
            w = batch[2].to(dev, non_blocking=True) if len(batch) == 4 else None
            is_pseudo = batch[3].to(dev, non_blocking=True) if len(batch) == 4 else None
            if i % accum == 0:
                opt.zero_grad(set_to_none=True)
            # The forward pass in bfloat16 where the GPU supports it (faster,
            # half the memory); the loss in full precision.
            with autocast(dev, t["amp"]):
                logit = model(x)
            # MSE on the sigmoid of the logit, or BCE on the logit (train.loss,
            # src/loss.py); the prediction is the sigmoid either way.
            # With pseudo-labels the loss mixes labelled and weighted
            # pseudo-labelled photographs; train_rmse below does not.
            loss = loss_fn(logit, y, w, kind)
            if track:
                # Unweighted, per kind, outside the graph: logging only.
                if is_pseudo is None:
                    is_pseudo = torch.zeros_like(y)
                with torch.no_grad():
                    se = (to_prediction(logit) - y) ** 2
                    sq_err += torch.stack([(se * (1 - is_pseudo)).sum(), (se * is_pseudo).sum()])
                    counts += torch.stack([(1 - is_pseudo).sum(), is_pseudo.sum()])
            # Divided by `accum`, the summed micro-batch gradients are the mean
            # over the whole batch, as without accumulation: same learning rate.
            (loss / accum).backward()
            losses.append(loss.item())
            if (i + 1) % accum:
                continue                            # keep accumulating
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
        # train_rmse is measured on augmented photographs while the weights were
        # still changing, so it is only a rough guide; val_rmse (fold runs) is
        # computed after the epoch on every photograph of the held-out fold.
        # With pseudo-labels, train_rmse counts the labelled photographs only
        # (against their true labels, comparable with runs without), and
        # train_pseudo_rmse the test photographs (unweighted, against the
        # teachers' labels): how closely the student follows the teachers.
        # With soft targets, train_rmse is against the blended training target.
        if not track:
            row = {"epoch": epoch, "train_rmse": math.sqrt(np.mean(losses))}
        else:
            s, c = sq_err.tolist(), counts.tolist()
            row = {"epoch": epoch, "train_rmse": math.sqrt(s[0] / c[0])}
            if pseudo is not None:
                row["train_pseudo_rmse"] = math.sqrt(s[1] / c[1])
        row["seconds"] = round(time.time() - start)
        if val_dl is not None:
            row["val_rmse"] = rmse(va[TARGET], predict(net, val_dl, t["amp"]))
        log.append(row)
        lrs = {g["name"]: g["lr"] for g in opt.param_groups}
        tracking.log({**row, "lr": lrs["head"], "lr_backbone": lrs.get("backbone", lrs["head"])})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = {"config": cfg, "state_dict": net.state_dict(), "fold": a.fold}
    if soft is not None:
        saved["soft_target_files"] = soft[1]          # every teacher *_val.csv with its sha256
    torch.save(saved, out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the four folds' files for the
        # out-of-fold RMSE in EXPERIMENTS.md.
        p = predict(net, val_dl, t["amp"])
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
