"""Read a model's pooled out-of-fold errors: tables, the worst photographs, and two figures.

    python scripts/report.py models/<name>
    python scripts/report.py models/<name> --vs models/<other>    # paired page bootstrap

The four *_val.csv files are pooled exactly as in scripts/oof.py (eval_ok == 1
rows) and joined with data/raw/train.csv for the page metadata. The baseline
is each photograph's training-fold mean (all training rows of the other three
folds), which is what an untrained model of that fold predicts.

Writes, next to the checkpoints:
  report.txt         everything printed below
  report.png         the four-panel regression report, residuals by family
  report_fold.png    the same, residuals by fold (each fold is a set of layouts)

Analysis only: it changes no model and is not an EXPERIMENTS.md step.
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from src.config import ROOT
from src.evaluate import TARGET, by_slice, page_bootstrap, regression_report, regression_table, worst

META = ["page_id", "layout_id", "lang", "font", "size_pt", "photographer"]


def load_oof(run: Path, train: pd.DataFrame) -> pd.DataFrame:
    """The four validation files stacked, with the fold, the training-fold mean and the page metadata."""
    files = sorted(run.glob("*_fold?_*_val.csv"))
    if len(files) != 4:
        sys.exit(f"error: expected four *_val.csv files in {run}, found {len(files)}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["fold"] = int(re.search(r"_fold(\d)_", f.name).group(1))
        df["baseline"] = train.loc[~train["image_id"].isin(df["image_id"]), TARGET].mean()
        frames.append(df)
    oof = pd.concat(frames, ignore_index=True)
    if oof["image_id"].duplicated().any():
        sys.exit(f"error: a photograph appears in two validation files of {run}")
    oof = oof.merge(train[["image_id"] + META], on="image_id", how="left", validate="one_to_one")
    return oof[oof["eval_ok"] == 1].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="models/<name>, with four *_val.csv")
    ap.add_argument("--vs", type=Path, help="another models/<name>: paired page bootstrap, this run as B")
    ap.add_argument("--worst", type=int, default=20, help="how many of the largest errors to list")
    args = ap.parse_args()

    train = pd.read_csv(ROOT / "data" / "raw" / "train.csv")
    df = load_oof(args.run, train)
    y, p = df[TARGET].to_numpy(), df["pred"].to_numpy()
    lines = []

    def out(s=""):
        print(s)
        lines.append(str(s))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    out(f"{args.run.name}: pooled out-of-fold, {len(df)} photographs (eval_ok == 1)\n")
    out(regression_table(y, p, df["baseline"]).round(4))

    out("\nper fold (validation fold against its own training-fold mean)")
    rows = []
    for k, g in df.groupby("fold"):
        t = regression_table(g[TARGET], g["pred"], g["baseline"])
        rows.append({"fold": k, "n": len(g), "families": "/".join(sorted(g["family"].unique())),
                     **t.loc["model", ["rmse", "mae", "bias", "spread ratio", "spearman"]].to_dict(),
                     "baseline rmse": t.loc["train mean", "rmse"]})
    out(pd.DataFrame(rows).set_index("fold").round(4))

    for col in ["family", "lang", "size_pt"]:
        out(f"\nby {col}")
        out(by_slice(df, p, col).round(4))

    res = df.assign(res=p - y)
    page_part = float((res.groupby("page_id")["res"].transform("mean") ** 2).mean() / (res["res"] ** 2).mean())
    out(f"\nshare of the MSE that is a per-page offset: {page_part:.2f} (the rest is photo to photo)")

    out(f"\nthe {args.worst} largest errors (error = pred - true)")
    out(worst(df, p, args.worst).round(3).to_string(index=False))

    if args.vs is not None:
        other = load_oof(args.vs, train).set_index("image_id")["pred"]
        if set(other.index) != set(df["image_id"]):
            sys.exit(f"error: {args.vs} and {args.run} do not cover the same photographs")
        b = page_bootstrap(y, other.loc[df["image_id"]].to_numpy(), p, df["page_id"])
        out(f"\npaired page bootstrap, A = {args.vs.name}, B = {args.run.name}, {b['pages']} pages")
        out(f"RMSE A {b['rmse_a']:.4f}  B {b['rmse_b']:.4f}  B - A {b['diff']:+.4f}  "
            f"95% [{b['lo']:+.4f}, {b['hi']:+.4f}]  B better in {b['share_b_better']:.0%} of draws")

    for by, name in [("family", "report.png"), ("fold", "report_fold.png")]:
        _, fig = regression_report(df, y, p, df["baseline"], by=by, title=args.run.name)
        fig.savefig(args.run / name, dpi=100, bbox_inches="tight")
    (args.run / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {args.run / 'report.txt'}, report.png, report_fold.png")


if __name__ == "__main__":
    main()
