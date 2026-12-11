"""Pack the fold checkpoints of the two selected submissions into one zip each.

    python scripts/pack_checkpoints.py

Writes models/submission1_step39.zip and models/submission2_step49.zip. Each zip
holds 16 checkpoints (4 model folders x 4 folds) under their paths in the repo
(models/<folder>/<file>.pt), so unzipping at the repo root puts them where the
README's predict command reads them. Prints the size in bytes and the SHA-256
of each zip for the README. An existing zip is never overwritten.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PACKS = {
    "submission1_step39.zip": [                       # ensemble of steps 33 + 34 + 37 + 38
        "convnext_tiny_avgmaxattn_pseudoens",         # step 33
        "convnext_tiny_avgmaxattn_pseudoens_w05",     # step 34
        "convnext_tiny_avgmaxattn_pseudoens_w05_1536",  # step 37
        "convnext_tiny_avgmaxattn_pseudoens_w05_2048",  # step 38
    ],
    "submission2_step49.zip": [                       # ensemble of steps 25 + 42 + 43 + 46
        "convnext_tiny_avgmaxattn_llrd",              # step 25
        "convnext_tiny_avgmaxattn_llrd_sq1536",       # step 42
        "convnext_tiny_avgmaxattn_llrd_sq2048",       # step 43
        "convnext_small_avgmaxattn_llrd",             # step 46
    ],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    models = ROOT / "models"
    # Check everything before writing anything.
    for name, folders in PACKS.items():
        if (models / name).exists():
            sys.exit(f"models/{name} exists already; delete it first to rebuild it")
        for d in folders:
            cks = sorted((models / d).glob("*_fold?_*.pt"))
            if len(cks) != 4:
                sys.exit(f"models/{d}: expected 4 fold checkpoints, found {len(cks)}")

    for name, folders in PACKS.items():
        out = models / name
        # Checkpoints barely compress: store them, which is fast and exact.
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as z:
            for d in folders:
                for ck in sorted((models / d).glob("*_fold?_*.pt")):
                    z.write(ck, ck.relative_to(ROOT).as_posix())
        with zipfile.ZipFile(out) as z:
            bad = z.testzip()
            if bad is not None:
                sys.exit(f"models/{name}: CRC check failed on {bad}")
            n = len(z.namelist())
        print(f"models/{name}: {n} checkpoints, {out.stat().st_size} bytes, sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
