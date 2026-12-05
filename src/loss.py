"""The loss, and how the network's output becomes a prediction: one pair, kept in one file.

The network returns a raw number (a logit). `to_prediction` maps it into
[0, 1], the range of the label; `loss_fn` scores that prediction. Training
(train.py), the checks (scripts/sanity.py) and prediction (src/evaluate.py,
hence predict.py) all use these two, so if you change what the output means
(another activation, classes instead of a number, ...), change both here and
every part of the pipeline follows. Changing one without the other trains a
model whose predictions mean something else than what it was trained for,
and nothing raises an error.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1]: the sigmoid, in full precision."""
    return torch.sigmoid(out.float())


LOSSES = ("mse", "bce")


def loss_fn(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None,
            kind: str = "mse") -> torch.Tensor:
    """The training loss of the prediction against the label (a number in [0, 1]).

    `kind` (config train.loss, missing means "mse"):
      mse  the squared error of the sigmoid prediction: the loss is the square
           of the metric (RMSE). Every run before step 40 trained with it.
      bce  binary cross-entropy on the logit with the label as a soft target,
           minus the label's own entropy (the KL divergence), so a perfect fit
           scores 0 as with mse; the subtracted term has no gradient. The
           prediction is still the sigmoid (to_prediction is unchanged), so a
           bce model is used exactly like an mse one. Why: the mse gradient
           through the sigmoid is p(1-p) times smaller, and it vanishes near 1,
           where most labels are; the bce gradient on the logit is just p - y.

    `w` (optional): one weight per photograph, for pseudo-labelled test
    photographs that should count less than labelled ones. The weighted losses
    are averaged over the photographs (not divided by the sum of the weights),
    so gradient accumulation stays exact whatever the micro-batch.
    Without `w` this is exactly the plain mean loss.
    """
    if kind == "mse":
        if w is None:
            return nn.functional.mse_loss(to_prediction(out), y)
        per = (to_prediction(out) - y) ** 2
    elif kind == "bce":
        y = y.float()
        entropy = -(torch.special.xlogy(y, y) + torch.special.xlogy(1 - y, 1 - y))
        per = nn.functional.binary_cross_entropy_with_logits(out.float(), y, reduction="none") - entropy
    else:
        raise ValueError(f"unknown loss {kind!r}, expected one of {LOSSES}")
    return per.mean() if w is None else (w.float() * per).mean()
