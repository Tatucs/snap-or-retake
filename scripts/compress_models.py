"""Write the compressed checkpoints of one model (CPU only, no images).

    python scripts/compress_models.py --model models/reference
    python scripts/compress_models.py --model models/reference --variants fp32,b1_8

For each fold: read the source checkpoint once (read only), write one
compressed .pt per variant into compressed_models/<name>/<variant>/, and run
three checks:
  1. round trip: the written file loads back to bit-identical weights;
  2. size: real file size - expected size <= fp32 container overhead + 1 % of the expected size
     + 512 bytes per packed layer;
  3. models/ is not changed: the sha256 of every source file is the same before and after.
Then write meta.json per variant. Nothing is written into models/.
The fp32 variant must exist (this run or an earlier one): check 2 needs its overhead.
"""
import argparse
import copy
import json

import torch

from src.compress import (VARIANTS, expected_size, load_compressed, out_dir, quantize_weights_, save_compressed,
                          sha256, skip_list)
from src.config import ROOT
from src.model import load_checkpoint

# Container records of one packed layer: codes and scale are 2 tensors where the fp32 file has 1
# (measured 250-310 B per layer on M1 and M2); without it, check 2 fails on the 25 k-weight M1.
PER_LAYER = 512


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="models/<name>, with the four *_fold{k}_seed42.pt")
    ap.add_argument("--variants", default=",".join(VARIANTS), help=f"comma-separated, from {list(VARIANTS)}")
    ap.add_argument("--overwrite", action="store_true", help="replace compressed files that already exist")
    a = ap.parse_args()

    src = (ROOT / a.model).resolve()
    name = src.name
    variants = a.variants.split(",")
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        ap.error(f"unknown variants {unknown}; expected some of {list(VARIANTS)}")
    variants = sorted(set(variants), key=list(VARIANTS).index)     # fp32 first: check 2 needs it

    sources = []
    for k in range(4):
        found = sorted(src.glob(f"*_fold{k}_seed42.pt"))
        if len(found) != 1:
            raise SystemExit(f"error: expected one *_fold{k}_seed42.pt in {src}, found {len(found)}")
        sources.append(found[0])
    for v in variants:
        for f in sources:
            target = out_dir(name, v) / f.name
            if target.exists() and not a.overwrite:
                raise SystemExit(f"error: {target} exists (pass --overwrite to replace it)")
    if "fp32" not in variants and not all((out_dir(name, "fp32") / f.name).exists() for f in sources):
        raise SystemExit(f"error: compress the fp32 variant of {name} first (the size check needs it)")

    before = {f: sha256(f) for f in sources}                       # check 3, part 1
    meta, compressions = {v: [] for v in variants}, {}
    for k, f in enumerate(sources):
        model, cfg = load_checkpoint(f)                            # torch.load: read only
        original = copy.deepcopy(model.state_dict())
        source = f.relative_to(ROOT).as_posix()
        overhead = None
        if "fp32" not in variants:
            overhead = (out_dir(name, "fp32") / f.name).stat().st_size - expected_size(model, 32, {})
        for v in variants:
            model.load_state_dict(original)
            if v == "fp32":
                bits, per_channel, skip, codes = 32, None, [], {}
            else:
                bits, per_channel, use_skip = VARIANTS[v]
                skip = skip_list(cfg, model) if use_skip else []
                codes = quantize_weights_(model, bits, per_channel, skip)
            compression = {"variant": v, "bits": bits, "per_channel": per_channel, "skip": skip}
            compressions[v] = compression                          # the same for the 4 folds
            d = out_dir(name, v)
            d.mkdir(parents=True, exist_ok=True)
            path = d / f.name
            save_compressed(path, model, cfg, k, source, before[f], compression, codes)

            # check 1: the file gives back exactly the weights in memory
            loaded, _ = load_compressed(path)
            mem, disk = model.state_dict(), loaded.state_dict()
            bad = [key for key in mem if not torch.equal(mem[key], disk[key])]
            if bad or mem.keys() != disk.keys():
                raise SystemExit(f"error: round trip of {path} is not bit-identical: {bad[:5]}")

            # check 2: real size = expected size + container overhead
            size, expected = path.stat().st_size, expected_size(model, bits, codes)
            if v == "fp32":
                overhead = size - expected
            elif abs(size - expected) > overhead + 0.01 * expected + PER_LAYER * len(codes):
                raise SystemExit(f"error: {path} has {size} bytes, expected {expected} + overhead {overhead} "
                                 f"(+1 %, +{PER_LAYER} B per packed layer): the packing is wrong")

            n_quant = sum(q.numel() for q, _ in codes.values())
            zeros = sum(int((q == 0).sum()) for q, _ in codes.values())
            meta[v].append({"fold": k, "file": path.name, "source": source, "source_sha256": before[f],
                            "file_size": size, "expected_size": expected, "quantized_weights": n_quant,
                            "zero_share": zeros / n_quant if n_quant else None})
            print(f"{name} fold {k} {v:5s}: {size:>11,d} bytes (expected {expected:>11,d}), "
                  f"zero share {meta[v][-1]['zero_share']}", flush=True)

    after = {f: sha256(f) for f in sources}                        # check 3, part 2
    changed = [str(f) for f in sources if before[f] != after[f]]
    if changed:
        raise SystemExit(f"error: source checkpoints changed during the run: {changed}")

    for v in variants:
        with open(out_dir(name, v) / "meta.json", "w", encoding="utf-8") as fh:
            json.dump({"model": name, **compressions[v], "folds": meta[v]}, fh, indent=2)
    print(f"sha256 of the {len(sources)} source checkpoints unchanged; wrote {len(variants)} variants "
          f"into {out_dir(name, variants[0]).parent}")


if __name__ == "__main__":
    main()
