"""The result table and the 3 figures of the compression study.

    python scripts/compress_summary.py

Reads compressed_models/<name>/<variant>/ (four *_val.csv, and meta.json for
the variants with files) of the 4 models and writes into compressed_models/:
  summary.csv     one row per model and variant: the measurements and the verdict (free, acceptable, harmful)
  fig_bits.png    OOF RMSE against bits (per channel), one line per model
  fig_techniques_<model>.png  OOF RMSE against bits for the 3 techniques, one figure per model
  fig_methods.png dRMSE of the 3 techniques at 4 bits for each model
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
NAMES = {"M1": "SmallCNN", "M2": "ResNet18", "M3": "ConvNeXt-Tiny", "M4": "ConvNeXt-Nano"}   # for the figures
FILE_NAMES = {"M1": "smallcnn", "M2": "resnet18", "M3": "convnext_tiny", "M4": "convnext_nano"}
TECHNIQUES = {"b1": (8, 4, 3, 2), "b2": (8, 4), "b3": (4,)}  # technique -> bits with results
TECHNIQUE_NAMES = {"b1": "per channel", "b2": "per tensor", "b3": "per channel, stem and head fp32"}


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
    label_mean = float(pooled(OUT_ROOT / base["name"].iloc[0] / "fp32")[TARGET].std(ddof=0))  # RMSE of the label mean
    colors = {mid: f"C{i}" for i, mid in enumerate(sorted(s["model"].unique()))}
    models = s.groupby("model")

    # Figure 1: OOF RMSE against bits, per channel
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mid, g in models:
        g = g.set_index("variant")
        pts = [(x, g.loc[v, "oof_rmse"]) for x, (v, _) in enumerate(B1_BITS) if v in g.index]
        ax.plot(*zip(*pts), "o-", color=colors[mid], label=NAMES[mid])
        ax.axhline(g.loc["fp32", "oof_rmse"], color=colors[mid], ls="--", lw=0.8, label=f"{NAMES[mid]} baseline")
    ax.axhline(label_mean, color="k", ls=":", lw=1, label=f"label mean {label_mean:.4f} (~random guessing)")
    ax.set_xticks(range(len(B1_BITS)), [str(b) for _, b in B1_BITS])
    ax.set(xlabel="bits per weight (per channel)", ylabel="OOF RMSE",
           title="OOF RMSE against bits, per-channel quantization")
    h, lab = ax.get_legend_handles_labels()                  # models in column 1, baselines in column 2
    order = [*range(0, len(h) - 1, 2), *range(1, len(h) - 1, 2), len(h) - 1]
    ax.legend([h[k] for k in order], [lab[k] for k in order], fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "fig_bits.png", dpi=150)
    plt.close(fig)

    # Figures 2a-d: the 3 techniques for each model, OOF RMSE against bits
    for mid, g in models:
        g = g.set_index("variant")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for (prefix, bits), color in zip(TECHNIQUES.items(), ["C0", "C1", "C2"]):
            pts = [(x, g.loc[f"{prefix}_{b}", "oof_rmse"]) for x, (_, b) in enumerate(B1_BITS)
                   if b in bits and f"{prefix}_{b}" in g.index]
            if prefix == "b1":                               # the per-channel line starts at fp32
                pts.insert(0, (0, g.loc["fp32", "oof_rmse"]))
            ax.plot(*zip(*pts), "o-", color=color, label=TECHNIQUE_NAMES[prefix])
        ax.axhline(g.loc["fp32", "oof_rmse"], color="grey", ls="--", lw=0.8, label=f"{NAMES[mid]} baseline")
        ax.axhline(label_mean, color="k", ls=":", lw=1, label=f"label mean {label_mean:.4f} (~random guessing)")
        ax.set_xticks(range(len(B1_BITS)), [str(b) for _, b in B1_BITS])
        ax.set(xlabel="bits per weight", ylabel="OOF RMSE",
               title=f"{NAMES[mid]}: compression technique comparison")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT_ROOT / f"fig_techniques_{FILE_NAMES[mid]}.png", dpi=150)
        plt.close(fig)

    # Figure 3: the 3 techniques at 4 bits, dRMSE
    fig, ax = plt.subplots(figsize=(7, 4.5))
    mids = sorted(s["model"].unique())
    for j, prefix in enumerate(TECHNIQUES):
        vals = [s.loc[(s["model"] == m) & (s["variant"] == f"{prefix}_4"), "delta"] for m in mids]
        ax.bar(np.arange(len(mids)) + (j - 1) * 0.27, [x.iloc[0] if len(x) else np.nan for x in vals],
               width=0.27, label=TECHNIQUE_NAMES[prefix])
    ax.set_xticks(range(len(mids)), [NAMES[m] for m in mids])
    ax.set(ylabel="dRMSE against fp32", title="4 bits: compression technique comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_ROOT / "fig_methods.png", dpi=150)
    plt.close(fig)

    # Figure 4: size against accuracy, every variant with a file
    fig, ax = plt.subplots(figsize=(8, 5))
    f = s[s["file_size"].notna()]
    for mid, g in f.groupby("model"):
        ax.scatter(g["file_size"] / 1e6, g["oof_rmse"], color=colors[mid], label=NAMES[mid])
    circled = [("M3", "b1_4"), ("M4", "b1_8")]               # the pair of hypothesis H6
    for mid, v in circled:
        r = f[(f["model"] == mid) & (f["variant"] == v)]
        if len(r):
            ax.scatter(r["file_size"] / 1e6, r["oof_rmse"], s=160, facecolors="none", edgecolors="k")
    ax.set_xscale("log")
    ax.set(xlabel="real file size of one fold checkpoint (MB, log)", ylabel="OOF RMSE",
           title=f"size against accuracy\n(circled: {NAMES['M3']} 4 bits and {NAMES['M4']} 8 bits, per channel)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    place_labels(fig, ax, f["file_size"].to_numpy() / 1e6, f["oof_rmse"].to_numpy(), f["variant"].tolist(),
                 [colors[m] for m in f["model"]])
    fig.savefig(OUT_ROOT / "fig_size.png", dpi=150)
    plt.close(fig)
    print(f"-> {OUT_ROOT / 'summary.csv'} and {3 + len(mids)} figures")


def place_labels(fig, ax, xs, ys, texts, colors) -> None:
    """Puts each label, in the colour of its point, at the nearest free spot around it, with a line if it is far."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    pad = 5                                                   # half the marker size, in pixels
    taken = [matplotlib.transforms.Bbox.from_extents(px - pad, py - pad, px + pad, py + pad) for px, py in pts]
    frame = ax.get_window_extent(rend)
    dirs = [(1, 0.4), (1, -0.6), (-1, 0.4), (-1, -0.6), (0, 1), (0, -1.4), (1, 1), (-1, 1), (1, -1.4), (-1, -1.4)]
    for i in np.argsort(-pts[:, 1]):                          # top to bottom
        best = None
        for radius in [4, 9, 15, 22, 30, 40]:
            for dx, dy in dirs:
                a = ax.annotate(texts[i], (xs[i], ys[i]), xytext=(dx * radius, dy * radius),
                                textcoords="offset points", fontsize=6, color=colors[i],
                                ha="left" if dx > 0 else "right" if dx < 0 else "center", va="center")
                bb = a.get_window_extent(rend).expanded(1.05, 1.1)
                hits = sum(bb.overlaps(t) for t in taken) + (0 if frame.contains(bb.x0, bb.y0)
                                                               and frame.contains(bb.x1, bb.y1) else 10)
                if best is None or hits < best[0]:
                    if best is not None:
                        best[1].remove()
                    best = (hits, a, bb, radius)
                else:
                    a.remove()
                if hits == 0:
                    break
            if best[0] == 0:
                break
        _, a, bb, radius = best
        if radius > 9:
            a.remove()
            ax.annotate(texts[i], (xs[i], ys[i]), xytext=a.xyann, textcoords="offset points", fontsize=6,
                        color=colors[i], ha=a.get_ha(), va="center",
                        arrowprops={"arrowstyle": "-", "lw": 0.6, "color": colors[i], "shrinkA": 1, "shrinkB": 4})
        taken.append(bb)

if __name__ == "__main__":
    main()
