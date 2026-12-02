"""Which --micro-batch fits on this GPU? A few real training steps per size, peak memory and speed.

    python scripts/fit_check.py --config configs/convnext_tiny_1024.yaml
    python scripts/fit_check.py --config configs/convnext_tiny_1024.yaml --micro-batch 2 4 8 --grad-checkpoint on

For every micro-batch size (smallest first) it builds the config's network,
runs a few full training steps (bf16 forward, fp32 loss, backward, clipping,
AdamW step) on random images of the config's image_size, and reports the peak
GPU memory and the throughput. Random pixels cost exactly the memory and time
of real photographs, so no data is needed; the data loader is not measured.

What to read in the table:
  - "OOM": does not fit (with "Prefer No Sysmem Fallback" on, this is what
    overflowing VRAM looks like).
  - "spills": peak above the card's VRAM. Without that setting Windows quietly
    moves memory into shared RAM instead of failing, and training gets several
    times slower. Treat it as not fitting.
  - "tight": over 90 % of VRAM. Works here, but other programs on the GPU (the
    desktop, a browser) can push it over.
  - Pick the fitting size with the highest img/s. Bigger is not always faster.

The micro-batch never changes the effective batch (train.batch_size). For
ConvNeXt (LayerNorm) it changes only memory and speed, so the choice is not
an EXPERIMENTS.md step. For BatchNorm networks (SmallCNN, ResNet-18) the
micro-batch is what BatchNorm sees: changing it changes the result and is a
step. Keep it at 8 or more there if possible.

--grad-checkpoint overrides model.grad_checkpoint: `both` (default) measures
the network with and without it, so you see what it buys and what it costs.
Checkpointing itself never changes the result (see src/model.run_segments).
Run it while nothing else trains on the GPU: the numbers would be meaningless.
"""
from __future__ import annotations

import argparse
import copy
import time

import torch

from src.config import autocast, load_config
from src.data import canvas_shape, channels
from src.loss import loss_fn
from src.model import build_model


def measure(cfg: dict, micro: int, steps: int, warmup: int = 2) -> dict:
    """Peak memory (GiB) and images per second of `steps` training steps at micro-batch `micro`."""
    dev = torch.device("cuda")
    t, (h, w) = cfg["train"], canvas_shape(cfg["data"]["image_size"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg, prior=0.7).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)    # memory as in training: two states per weight
    x = torch.rand(micro, channels(cfg), h, w, device=dev)
    y = torch.rand(micro, device=dev)
    try:
        for i in range(warmup + steps):
            if i == warmup:
                torch.cuda.synchronize()
                start = time.time()
            opt.zero_grad(set_to_none=True)
            with autocast(dev, t["amp"]):
                logit = model(x)
            loss_fn(logit, y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        sec = time.time() - start
        return {"peak": torch.cuda.max_memory_reserved() / 2**30, "img_s": steps * micro / sec}
    except torch.cuda.OutOfMemoryError:
        return {"peak": None, "img_s": None}
    finally:
        del model, opt, x, y
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--micro-batch", type=int, nargs="+", default=None,
                    help="sizes to try (default: every divisor of train.batch_size)")
    ap.add_argument("--grad-checkpoint", choices=["both", "on", "off", "config"], default="both")
    ap.add_argument("--steps", type=int, default=5, help="timed steps per size, after 2 warm-up steps")
    a = ap.parse_args()

    if not torch.cuda.is_available():
        ap.error("no GPU visible: run it with the GPU compose overlay (see CLAUDE.md)")
    cfg = load_config(a.config)
    bs = cfg["train"]["batch_size"]
    sizes = sorted(a.micro_batch or [d for d in range(1, bs + 1) if bs % d == 0])
    bad = [m for m in sizes if m < 1 or bs % m]
    if bad:
        ap.error(f"--micro-batch {bad}: each must be a positive divisor of batch_size {bs}")

    if a.grad_checkpoint == "config":
        modes = [bool(cfg["model"].get("grad_checkpoint", False))]
    else:
        modes = {"both": [False, True], "on": [True], "off": [False]}[a.grad_checkpoint]

    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / 2**30
    print(f"{props.name}, {vram:.2f} GiB VRAM; image_size {cfg['data']['image_size']}, "
          f"batch_size {bs}, amp {cfg['train']['amp']}")
    print(f"{'grad_ckpt':>9} {'micro':>5} {'accum':>5} {'peak GiB':>9} {'img/s':>7}  verdict")

    best = None
    for gc in modes:
        c = copy.deepcopy(cfg)
        c["model"]["grad_checkpoint"] = gc
        for m in sizes:
            r = measure(c, m, a.steps)
            if r["peak"] is None:
                verdict = "OOM"
            elif r["peak"] > vram:
                verdict = "spills into shared RAM: too big"
            elif r["peak"] > 0.9 * vram:
                verdict = "tight"
            else:
                verdict = "fits"
            peak = "-" if r["peak"] is None else f"{r['peak']:.2f}"
            img_s = "-" if r["img_s"] is None else f"{r['img_s']:.1f}"
            print(f"{'on' if gc else 'off':>9} {m:>5} {bs // m:>5} {peak:>9} {img_s:>7}  {verdict}",
                  flush=True)
            if verdict in ("fits", "tight") and (best is None or r["img_s"] > best[2]):
                best = (gc, m, r["img_s"])
            if verdict.startswith(("OOM", "spills")):
                break                       # larger sizes only get worse

    if best is None:
        print("\nnothing fits: lower image_size, or turn grad_checkpoint on")
        return
    gc, m, img_s = best
    print(f"\nfastest that fits: --micro-batch {m} with model.grad_checkpoint: {str(gc).lower()} "
          f"({img_s:.1f} img/s, about {3000 / img_s / 60:.1f} min per 3000 training photos "
          f"before data loading)")


if __name__ == "__main__":
    main()
