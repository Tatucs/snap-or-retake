"""Predict the validation folds with the compressed checkpoints of one model (GPU).

    python scripts/compress_eval.py --model reference --variants bf16_check
    python scripts/compress_eval.py --model convnext_tiny_avgmaxattn_llrd --batch 8

For each variant and fold: load compressed_models/<name>/<variant>/*_fold{k}_seed42.pt
with load_compressed, predict the photographs of validation fold k and write
*_val.csv next to it (the same format as models/, so scripts/oof.py works).
Every variant computes in fp32 (amp off), except bf16_check: it loads the fp32
files and computes with bf16 autocast, as in training. bf16_check is the
harness check: it is compared with the *_val.csv files in
models/<name>/ (same image_id order, max |pred difference| <= 2e-3, the same pooled OOF
RMSE to 4 decimals). This script only reads the compressed files and models/<name>/*_val.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.compress import MODELS_ROOT, VARIANTS, load_compressed, out_dir
from src.evaluate import TARGET, predict, rmse
from src.train import make_loader, split_folds

EVAL_VARIANTS = ["fp32", "bf16_check", *[v for v in VARIANTS if v != "fp32"]]


def pooled_rmse(frames: list[pd.DataFrame]) -> float:
    df = pd.concat(frames, ignore_index=True)
    df = df[df["eval_ok"] == 1]
    return rmse(df[TARGET], df["pred"])


def harness_check(name: str, frames: list[pd.DataFrame], files: list[str]) -> None:
    """bf16_check against the original validation files of models/<name>/."""
    orig = [pd.read_csv(MODELS_ROOT / name / f) for f in files]
    same_order = all(o["image_id"].tolist() == n["image_id"].tolist() for o, n in zip(orig, frames))
    max_diff = max(float(np.abs(o["pred"].to_numpy() - n["pred"].to_numpy()).max()) for o, n in zip(orig, frames))
    r_orig, r_new = pooled_rmse(orig), pooled_rmse(frames)
    ok = same_order and max_diff <= 2e-3 and round(r_orig, 4) == round(r_new, 4)
    print(f"harness check {name}: same image_id order {same_order}, max |pred diff| {max_diff:.2e}, "
          f"OOF RMSE models/ {r_orig:.4f} vs bf16_check {r_new:.4f} -> {'PASS' if ok else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the model folder name, e.g. reference")
    ap.add_argument("--variants", default=",".join(EVAL_VARIANTS), help=f"comma-separated, from {EVAL_VARIANTS}")
    ap.add_argument("--batch", type=int, default=8, help="batch size (does not change the predictions)")
    a = ap.parse_args()

    variants = a.variants.split(",")
    unknown = [v for v in variants if v not in EVAL_VARIANTS]
    if unknown:
        ap.error(f"unknown variants {unknown}; expected some of {EVAL_VARIANTS}")

    for v in variants:
        src = out_dir(a.model, "fp32" if v == "bf16_check" else v)
        dst = out_dir(a.model, v)
        dst.mkdir(parents=True, exist_ok=True)
        start, frames, files = time.time(), [], []
        for k in range(4):
            found = sorted(src.glob(f"*_fold{k}_seed42.pt"))
            if len(found) != 1:
                raise SystemExit(f"error: expected one *_fold{k}_seed42.pt in {src}, found {len(found)}")
            model, cfg = load_compressed(found[0])
            _, va = split_folds(cfg, str(k))                 # the same fold assignment as training
            dl = make_loader(cfg, va, augment=False, batch_size=a.batch)
            p = predict(model, dl, amp=(v == "bf16_check"))
            res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
            files.append(found[0].name.replace(".pt", "_val.csv"))
            res.to_csv(dst / files[-1], index=False)
            frames.append(res)
        print(f"{a.model} {v}: OOF RMSE {pooled_rmse(frames):.4f} ({time.time() - start:.0f} s)", flush=True)
        if v == "bf16_check":
            harness_check(a.model, frames, files)


if __name__ == "__main__":
    main()
