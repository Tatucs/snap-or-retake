"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


def lr_at(step: int, total: int, warmup: float) -> float:
    """Linear warm-up, then a cosine down to zero; a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                 backbone_lr: float | None = None, layer_decay: float | None = None,
                 attn_head_lr: bool = False) -> list[dict]:
    """AdamW groups: weight decay on weights only (lab 4), and a learning rate per part (L6).

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the BatchNorm
    scales and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay. ConvNeXt's `layer_scale` is a
    per-channel scale too, stored as (C, 1, 1): it is matched by name and
    gets no decay either.

    The head (`model.head`, the new output layer) trains at `lr`; everything
    else is the backbone and trains at `backbone_lr`. A fine-tuned pretrained
    backbone takes a lower rate than the new head (L6, guide section 18), so
    that it adapts without drifting far from its pretrained features.
    `backbone_lr=None` means the same rate everywhere, as before.

    `attn_head_lr`: the attention pooling's scoring convolution (`model.attn`)
    is new and randomly initialised too, and with True it trains at `lr` with
    the head. False (the default) keeps it with the backbone, as step 18 ran.

    `layer_decay` (layer-wise learning-rate decay, None or 1 = off): the
    backbone is split by depth with the model's `layer_id(name)` (0 = stem,
    `model.num_layers` = the last stage and the final norm), and depth d trains
    at backbone_lr * layer_decay ** (num_layers - d). The last stage keeps
    backbone_lr, the stem moves least: early layers hold the general edge and
    texture features that transfer as they are.

    Each group carries its own peak "lr"; LambdaLR multiplies every group's
    peak by the same warm-up-cosine factor, so the ratio stays fixed. Note
    that AdamW's decoupled decay is scaled by the group's rate, so a lower
    backbone rate also means proportionally less decay there.
    """
    backbone_lr = lr if backbone_lr is None else float(backbone_lr)
    if not backbone_lr > 0:
        raise ValueError(f"train.backbone_lr must be positive, got {backbone_lr}")
    layered = layer_decay is not None and float(layer_decay) != 1.0
    if layered:
        if not 0 < float(layer_decay) < 1:
            raise ValueError(f"train.layer_decay must be in (0, 1), got {layer_decay}")
        if not hasattr(model, "layer_id"):
            raise ValueError(f"{type(model).__name__} has no layer_id: train.layer_decay is not supported")
    head = ("head.", "attn.") if attn_head_lr else ("head.",)
    parts: dict[str, tuple[float, list]] = {}       # group name -> (rate, [(name, param)])
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith(head):
            key, rate = "head", lr
        elif layered:
            depth = model.layer_id(n)
            key = "backbone" if depth == model.num_layers else f"backbone_d{depth}"
            rate = backbone_lr * float(layer_decay) ** (model.num_layers - depth)
        else:
            key, rate = "backbone", backbone_lr
        parts.setdefault(key, (rate, []))[1].append((n, p))
    groups = []
    for part, (part_lr, params) in parts.items():
        decay = [p for n, p in params if p.ndim > 1 and not n.endswith("layer_scale")]
        no_decay = [p for n, p in params if p.ndim <= 1 or n.endswith("layer_scale")]
        for suffix, wd, chosen in (("", weight_decay, decay), ("_no_decay", 0.0, no_decay)):
            if chosen:
                groups.append({"params": chosen, "weight_decay": wd, "lr": part_lr,
                               "name": part + suffix})
    if not any(g["name"].startswith("head") for g in groups):
        raise ValueError("the model has no `head.` parameters: cannot split backbone and head")
    return groups
