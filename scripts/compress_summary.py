"""The result table and the 3 figures of the compression study.

    python scripts/compress_summary.py

Reads compressed_models/<name>/<variant>/ (four *_val.csv, and meta.json for
the variants with files) of the 4 models and writes into compressed_models/:
  summary.csv     one row per model and variant: the measurements and the verdict (free, acceptable, harmful)
  fig_bits.png    OOF RMSE against bits (B1), one line per model
  fig_methods.png dRMSE of b1_4, b2_4 and b3_4 for each model
  fig_size.png    real file size against OOF RMSE, every variant with a file
All scores use the eval_ok == 1 rows only, as scripts/oof.py does.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.compress import OUT_ROOT, VARIANTS
from src.evaluate import TARGET, regression_table, rmse

MODELS = {"reference": "M1", "resnet18_1024": "M2",
          "convnext_tiny_avgmaxattn_llrd": "M3", "convnext_nano_avgmaxattn_llrd": "M4"}
FREE, ACCEPTABLE = 0.0005, 0.002                    # dRMSE limits of the verdict
EVAL_VARIANTS = ["fp32", "bf16_check", *[v for v in VARIANTS if v != "fp32"]]   # as in compress_eval.py
B1_BITS = [("fp32", 32), ("b1_8", 8), ("b1_4", 4), ("b1_3", 3), ("b1_2", 2)]


def pooled(d) -> pd.DataFrame:
    files = sorted(d.glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"error: expected four *_val.csv files in {d}, found {len(files)}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df["eval_ok"] == 1].set_index("image_id").sort_index()


def verdict(delta: float) -> str:
    return "free" if delta <= FREE else "acceptable" if delta <= ACCEPTABLE else "harmful"


def main() -> None:
    rows = []
    for name, mid in MODELS.items():
        if not (OUT_ROOT / name / "fp32").exists():
            print(f"{mid} {name}: no fp32 results, left out")
            continue
        base = pooled(OUT_ROOT / name / "fp32")
        base_rmse = rmse(base[TARGET], base["pred"])
        base_size = json.loads((OUT_ROOT / name / "fp32" / "meta.json").read_text())["folds"][0]["file_size"]
        for v in EVAL_VARIANTS:
            d = OUT_ROOT / name / v
            if not d.exists():
                continue
            df = pooled(d)
            if not df.index.equals(base.index):
                raise SystemExit(f"error: {d} does not have the same photographs as the fp32 run")
            t = regression_table(df[TARGET], df["pred"]).loc["model"]
            r = rmse(df[TARGET], df["pred"])
            row = {"model": mid, "name": name, "variant": v, "oof_rmse": r, "delta": r - base_rmse,
                   "delta_pct": 100 * (r - base_rmse) / base_rmse, "fidelity": rmse(base["pred"], df["pred"]),
                   "bias": t["bias"], "spread_ratio": t["spread ratio"], "verdict": verdict(r - base_rmse)}
            meta = d / "meta.json"
            if meta.exists():                            # bf16_check has no files
                folds = json.loads(meta.read_text())["folds"]
                zs = [f["zero_share"] for f in folds]
                row |= {"file_size": folds[0]["file_size"], "ratio": base_size / folds[0]["file_size"],
                        "zero_share": None if zs[0] is None else float(np.mean(zs))}
            rows.append(row)
    if not rows:
        raise SystemExit("error: no results in compressed_models/")
    s = pd.DataFrame(rows)
    s.to_csv(OUT_ROOT / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s.drop(columns="name").to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # The smallest file that is still acceptable, per model
    ok = s[s["file_size"].notna() & (s["delta"] <= ACCEPTABLE)]
    for mid, g in ok.groupby("model"):
        b = g.loc[g["file_size"].idxmin()]
        print(f"{mid}: smallest acceptable file {b['variant']} {b['file_size'] / 1e6:.3f} MB, dRMSE {b['delta']:+.4f}")

    base = s[s["variant"] == "fp32"]
    collapse = float(pooled(OUT_ROOT / base["name"].iloc[0] / "fp32")[TARGET].std(ddof=0))  # constant-prediction RMSE

    # Figure 1: OOF RMSE against bits (B1)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (mid, g) in enumerate(s.groupby("model")):
        g = g.set_index("variant")
        pts = [(x, g.loc[v, "oof_rmse"]) for x, (v, _) in enumerate(B1_BITS) if v in g.index]
        ax.plot(*zip(*pts), "o-", color=f"C{i}", label=mid)
        b0 = g.loc["fp32", "oof_rmse"]
        ax.axhline(b0, color=f"C{i}", ls="--", lw=0.8)
        ax.axhspan(b0, b0 + ACCEPTABLE, color=f"C{i}", alpha=0.12)
    ax.axhline(collapse, color="k", ls=":", lw=1, label=f"collapse (label std {collapse:.4f})")
    ax.set_xticks(range(len(B1_BITS)), [str(b) for _, b in B1_BITS])
    ax.set(xlabel="bits per weight (B1, per channel)", ylabel="OOF RMSE",
           title="OOF RMSE against bits; dashed: fp32, band: acceptable (+0.002)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "fig_bits.png", dpi=150)

    # Figure 2: per channel against per tensor, and the stem/head effect, at 4 bits
    fig, ax = plt.subplots(figsize=(7, 4.5))
    methods = ["b1_4", "b2_4", "b3_4"]
    mids = sorted(s["model"].unique())
    for j, v in enumerate(methods):
        vals = [s.loc[(s["model"] == m) & (s["variant"] == v), "delta"] for m in mids]
        ax.bar(np.arange(len(mids)) + (j - 1) * 0.27, [x.iloc[0] if len(x) else np.nan for x in vals],
               width=0.27, label=v)
    ax.axhline(ACCEPTABLE, color="k", ls="--", lw=0.8, label="acceptable limit (+0.002)")
    ax.set_xticks(range(len(mids)), mids)
    ax.set(ylabel="dRMSE against fp32", title="4 bits: per channel (b1), per tensor (b2), stem and head fp32 (b3)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "fig_methods.png", dpi=150)

    # Figure 3: size against accuracy, every variant with a file
    fig, ax = plt.subplots(figsize=(8, 5))
    f = s[s["file_size"].notna()]
    for i, (mid, g) in enumerate(f.groupby("model")):
        ax.scatter(g["file_size"] / 1e6, g["oof_rmse"], color=f"C{i}", label=mid)
        for _, r in g.iterrows():
            ax.annotate(r["variant"], (r["file_size"] / 1e6, r["oof_rmse"]), fontsize=6,
                        xytext=(3, 2), textcoords="offset points")
    for mid, v in [("M3", "b1_4"), ("M4", "b1_8")]:          # the pair of hypothesis H6
        r = f[(f["model"] == mid) & (f["variant"] == v)]
        if len(r):
            ax.scatter(r["file_size"] / 1e6, r["oof_rmse"], s=160, facecolors="none", edgecolors="k")
    ax.set_xscale("log")
    ax.set(xlabel="real file size of one fold checkpoint (MB, log)", ylabel="OOF RMSE",
           title="size against accuracy (circled: M3 b1_4 and M4 b1_8)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "fig_size.png", dpi=150)
    print(f"-> {OUT_ROOT / 'summary.csv'} and 3 figures")


if __name__ == "__main__":
    main()
