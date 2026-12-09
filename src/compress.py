"""Weight-only quantization of a trained network, and the file format of a compressed checkpoint.

* B1: symmetric integers, one fp32 scale per output channel (8, 4, 3, 2 bits);
* B2: the same with one fp32 scale per tensor (8, 4 bits);
* B3: B1 at 4 bits, the stem and the head (with `attn`) keep their fp32 weights.

Only the weight of every nn.Conv2d and nn.Linear is quantized. Biases, norm
layers, layer scales and the in_mean/in_std buffers stay fp32. In the file the
integer codes are bit-packed (exactly ceil(n * bits / 8) bytes per layer);
load_compressed sets weight = code * scale, so the network computes with these
fp32 values. No image is read here.

The compressed files are written only into compressed_models/ (out_dir), never
into models/.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import ROOT
from src.model import build_model

OUT_ROOT = ROOT / "compressed_models"
MODELS_ROOT = ROOT / "models"

# variant -> (bits, per_channel, skip the stem and head); fp32 = the original weights in the same format
VARIANTS = {
    "fp32": None,
    "b1_8": (8, True, False),
    "b1_4": (4, True, False),
    "b1_3": (3, True, False),
    "b1_2": (2, True, False),
    "b2_8": (8, False, False),
    "b2_4": (4, False, False),
    "b3_4": (4, True, True),
}

# The exact layer names of the stem and the head for B3, by model.arch
SKIP = {
    "smallcnn": ["features.0.0", "head"],
    "resnet18": ["features.0", "head"],
    "convnext_tiny": ["features.0.0", "attn", "head"],
    "convnext_nano": ["stem.0", "attn", "head"],
}


def out_dir(name: str, variant: str) -> Path:
    """compressed_models/<name>/<variant>. Stops if the path is inside models/."""
    d = (OUT_ROOT / name / variant).resolve()
    if d.is_relative_to(MODELS_ROOT.resolve()) or not d.is_relative_to(OUT_ROOT.resolve()):
        raise SystemExit(f"error: output path {d} is not inside {OUT_ROOT}")
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def skip_list(cfg: dict, model: nn.Module) -> list[str]:
    """The B3 skip list of this model; every name must be a Conv2d/Linear of the model."""
    names = SKIP[cfg["model"].get("arch", "smallcnn")]
    modules = dict(model.named_modules())
    for n in names:
        if not isinstance(modules.get(n), (nn.Conv2d, nn.Linear)):
            raise SystemExit(f"error: skip layer {n!r} is not a Conv2d/Linear of this model")
    return names


@torch.no_grad()
def quantize_weights_(model: nn.Module, bits: int, per_channel: bool = True, skip=()) -> dict:
    """Round every Conv2d/Linear weight to `bits`-bit symmetric integers and back, in place.

    Returns {layer name: (int8 codes, fp32 scale)} for the file.
    """
    qmax = 2 ** (bits - 1) - 1                       # 8 -> 127, 4 -> 7, 3 -> 3, 2 -> 1
    codes = {}
    for name, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)) and name not in skip:
            w = m.weight
            if per_channel:                          # one scale per output channel
                s = w.abs().flatten(1).amax(1).clamp_min(1e-12) / qmax
                s = s.view(-1, *[1] * (w.dim() - 1))
            else:                                    # one scale for the whole tensor
                s = w.abs().amax().clamp_min(1e-12) / qmax
            q = (w / s).round().clamp(-qmax, qmax)
            w.copy_(q * s)
            codes[name] = (q.to(torch.int8), s.float())
    return codes


def pack_codes(q: torch.Tensor, bits: int) -> torch.Tensor:
    """int codes in [-qmax, qmax] -> uint8 tensor with exactly ceil(n * bits / 8) bytes."""
    qmax = 2 ** (bits - 1) - 1
    u = (q.flatten().to(torch.int16) + qmax).to(torch.uint8).numpy()  # 0 ... 2*qmax < 2**bits (int16 first: int8 + 127 overflows)
    b = np.unpackbits(u[:, None], axis=1)[:, 8 - bits:]               # the low `bits` bits of each code
    return torch.from_numpy(np.packbits(b.ravel()))


def unpack_codes(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    """The inverse of pack_codes: n int16 codes in [-qmax, qmax]."""
    qmax = 2 ** (bits - 1) - 1
    b = np.unpackbits(packed.numpy())[: n * bits].reshape(n, bits)
    u = np.packbits(np.pad(b, ((0, 0), (8 - bits, 0))), axis=1).ravel()
    return torch.from_numpy(u.astype(np.int16) - qmax)


def save_compressed(path: Path, model: nn.Module, cfg: dict, fold, source: str, source_sha256: str,
                    compression: dict, codes: dict) -> None:
    """Write the compressed checkpoint: packed codes and scales, all other tensors fp32."""
    bits = compression["bits"]
    packed = {name: {"codes": pack_codes(q, bits), "shape": list(q.shape), "scale": s.clone()}
              for name, (q, s) in codes.items()}
    weights = {f"{name}.weight" for name in codes}
    state = {k: v.clone() for k, v in model.state_dict().items() if k not in weights}
    torch.save({"config": cfg, "fold": fold, "source": source, "source_sha256": source_sha256,
                "compression": compression, "packed": packed, "state_dict": state}, path)


def load_compressed(path: Path) -> tuple[nn.Module, dict]:
    """The network of a compressed checkpoint, with weight = code * scale for every packed layer."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    state = dict(ck["state_dict"])
    bits = ck["compression"]["bits"]
    for name, p in ck["packed"].items():
        n = int(np.prod(p["shape"]))
        q = unpack_codes(p["codes"], bits, n).view(p["shape"]).to(torch.float32)
        state[f"{name}.weight"] = q * p["scale"]
    model.load_state_dict(state, strict=True)
    return model, cfg


def expected_size(model: nn.Module, bits: int, codes: dict) -> int:
    """Expected file size without the container overhead: (bits * quantized weights + 32 * scales + 32 * all other tensors) / 8, in bytes."""
    n_quant = sum(q.numel() for q, _ in codes.values())
    n_scales = sum(s.numel() for _, s in codes.values())
    n_all = sum(v.numel() for v in model.state_dict().values())
    return int((bits * n_quant + 32 * n_scales + 32 * (n_all - n_quant)) / 8)
