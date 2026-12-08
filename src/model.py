"""The networks (lab 4's SmallCNN, pretrained ResNet-18, ConvNeXt-Tiny and -Small, ConvNeXt V2-Tiny and ConvNeXt-Nano), how the
config builds one, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import contextlib
import functools
import math
from pathlib import Path

import torch
import torch.nn as nn


@contextlib.contextmanager
def _keep_batchnorm_stats(segment: nn.Module):
    """Undo the running-statistics update of every BatchNorm in `segment` on exit.

    The recompute in the backward pass runs the segment in training mode a
    second time; without this, BatchNorm would move its running mean and
    variance twice per step (momentum ~0.19 instead of 0.1), and the eval-mode
    network, the one that is validated and submitted, would differ.
    """
    saved = [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
             for m in segment.modules()
             if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    try:
        yield
    finally:
        with torch.no_grad():
            for m, mean, var, count in saved:
                m.running_mean.copy_(mean)
                m.running_var.copy_(var)
                m.num_batches_tracked.copy_(count)


def run_segments(segments, x: torch.Tensor, grad_checkpoint: bool) -> torch.Tensor:
    """Run `segments` in order; with `grad_checkpoint`, as activation checkpoints.

    A checkpointed segment keeps only its input in the forward pass and
    recomputes its inner activations in the backward pass: much less memory
    for about a third more time per step. The result is the same as without:
    the random state is replayed (preserve_rng_state, so dropout and
    stochastic depth draw the same masks), autocast is restored for the
    recompute, and BatchNorm's running statistics are updated only once
    (_keep_batchnorm_stats). It acts only while gradients are on, so
    evaluation and prediction are untouched.
    """
    if not (grad_checkpoint and torch.is_grad_enabled()):
        for s in segments:
            x = s(x)
        return x
    from torch.utils.checkpoint import checkpoint

    for s in segments:
        x = checkpoint(s, x, use_reentrant=False,
                       context_fn=functools.partial(_checkpoint_contexts, s))
    return x


def _checkpoint_contexts(segment: nn.Module):
    """(forward context, recompute context) for torch.utils.checkpoint's context_fn."""
    return contextlib.nullcontext(), _keep_batchnorm_stats(segment)


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.

    `grad_checkpoint` checkpoints the stem and each conv-pool block
    (run_segments).
    """

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5, grad_checkpoint: bool = False):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def segments(self) -> list[nn.Module]:
        """The stem, then each conv block with its pooling (the same modules, so the same state_dict)."""
        f = self.features
        return [f[0]] + [f[i:i + 2] for i in range(1, len(f), 2)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = run_segments(self.segments(), (x - self.in_mean) / self.in_std,
                         self.grad_checkpoint and self.training)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class ResNet18Reg(nn.Module):
    """torchvision's ResNet-18 as a one-logit regressor on grey pages.

    conv1 takes one channel: its ImageNet weights are summed over RGB, which on
    a grey page gives the same response as copying the grey channel three
    times. The classifier is replaced by the same head as SmallCNN: average
    and maximum pooling concatenated (512 + 512) into one logit, with tiny
    weights and the bias at logit(prior).

    The input buffers default to the ImageNet statistics in grey (mean of the
    RGB means and stds), the range the pretrained filters were trained on.

    `grad_checkpoint` checkpoints the stem (conv1, bn1, relu, maxpool) and
    each of the 8 BasicBlocks (run_segments). BatchNorm still sees the whole
    micro-batch, and its running statistics still move once per forward pass.
    """

    IMAGENET_GREY_MEAN = 0.449
    IMAGENET_GREY_STD = 0.226

    def __init__(self, pretrained: bool = True, dropout: float = 0.0, prior: float = 0.5,
                 grad_checkpoint: bool = False):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv1.weight.copy_(net.conv1.weight.sum(dim=1, keepdim=True))
        self.features = nn.Sequential(conv1, net.bn1, net.relu, net.maxpool,
                                      net.layer1, net.layer2, net.layer3, net.layer4)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * 512, 1)
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("in_mean", torch.tensor(self.IMAGENET_GREY_MEAN))
        self.register_buffer("in_std", torch.tensor(self.IMAGENET_GREY_STD))
        # Pretrained filters expect the ImageNet range: train.py and sanity.py
        # leave these buffers alone instead of filling in the training-pixel stats.
        self.fixed_input_stats = pretrained

        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def segments(self) -> list[nn.Module]:
        """The stem, then the BasicBlocks of layer1..layer4 one by one."""
        f = self.features
        return [f[:4]] + [block for layer in f[4:] for block in layer]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = run_segments(self.segments(), (x - self.in_mean) / self.in_std,
                         self.grad_checkpoint and self.training)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class ConvNeXtTinyReg(nn.Module):
    """torchvision's ConvNeXt-Tiny as a one-logit regressor on grey pages.

    Same recipe as ResNet18Reg: the 4 x 4 stride-4 patchify stem takes one
    channel (ImageNet weights summed over RGB), the pretrained final
    LayerNorm is kept, and the classifier is replaced by the avg + max pooling
    head (768 + 768) into one logit with tiny weights and the bias at
    logit(prior).

    ConvNeXt normalises with LayerNorm, not BatchNorm, so every image is
    normalised on its own: gradient accumulation over micro-batches gives
    the same update as the full batch.

    `drop_path` is torchvision's stochastic depth (0.1 is its default for
    Tiny). `grad_checkpoint` checkpoints each CNBlock (run_segments); the
    stem and the three downsamplings are cheap and run as they are.

    `in_chans=3` keeps the pretrained RGB stem as it is and standardises with
    the ImageNet per-channel statistics (step 17, RGB input).

    `pool="attn"` replaces avg + max with attention pooling: a 1 x 1
    convolution scores every position, a softmax over the positions turns the
    scores into weights, and the head sees the weighted mean of the features
    (768). The scoring convolution starts at zero, so the untrained network
    pools by plain averaging; training learns where to look (text, not margins).
    `pool="avgmax_attn"` keeps avg + max and adds the attention-pooled vector
    (768 + 768 + 768): the head can fall back on the layout-independent avg +
    max where the attention looks in the wrong place (step 18, fold 2).
    Both defaults reproduce every earlier checkpoint.

    `taps` (multi-level head, default none) also pools stages 1-3, not only
    stage 4: for each stage k in `taps`, the avg and max over the positions of
    that stage's output after the pretrained LayerNorm that opens the next
    downsampling (`features[2k][0]`: 96, 192, 384 channels at stride 4, 8, 16)
    are appended to the head's input. Early stages keep the stroke-level
    detail (blur, noise, JPEG damage) that ImageNet training makes the last
    stage ignore; the pretrained norm puts every stage on a comparable scale,
    and no parameter is added except the wider head.

    `layer_id` gives each backbone parameter its depth for layer-wise
    learning-rate decay (src/optim.py): 0 the stem, 1-4 the stages, each with
    the downsampling in front of it, the final norm (and `attn`, when it is
    not trained at the head lr) with stage 4.

    `variant="small"` builds torchvision's ConvNeXt-Small instead (ImageNet-1k
    weights, as Tiny): the same stem, widths 96..768 and `features` layout,
    only stage 3 has 27 blocks instead of 9 (50.2M instead of 28.6M
    parameters, about 1.9x the compute). Everything above (pooling, taps,
    layer_id, checkpointing) applies unchanged. The default "tiny" reproduces
    every earlier checkpoint.
    """

    num_layers = 4
    VARIANTS = ("tiny", "small")
    POOLS = {"avgmax": 2, "attn": 1, "avgmax_attn": 3}   # pooled vectors of 768 each
    TAP_WIDTHS = {1: 96, 2: 192, 3: 384}                 # stage k's channels, normed at features[2k][0]

    IMAGENET_GREY_MEAN = 0.449
    IMAGENET_GREY_STD = 0.226
    IMAGENET_RGB_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_RGB_STD = (0.229, 0.224, 0.225)

    def __init__(self, pretrained: bool = True, dropout: float = 0.0, drop_path: float = 0.1,
                 grad_checkpoint: bool = False, prior: float = 0.5, in_chans: int = 1,
                 pool: str = "avgmax", taps=(), variant: str = "tiny"):
        super().__init__()
        from torchvision.models import ConvNeXt_Small_Weights, ConvNeXt_Tiny_Weights, convnext_small, convnext_tiny

        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, got {variant!r}")
        if pool not in self.POOLS:
            raise ValueError(f"model.pool must be one of {sorted(self.POOLS)}, got {pool!r}")
        taps = tuple(int(k) for k in taps)
        if any(k not in self.TAP_WIDTHS for k in taps) or list(taps) != sorted(set(taps)):
            raise ValueError(f"model.taps must be increasing stages from {sorted(self.TAP_WIDTHS)}, got {list(taps)}")
        build, weights = ((convnext_tiny, ConvNeXt_Tiny_Weights.IMAGENET1K_V1) if variant == "tiny"
                          else (convnext_small, ConvNeXt_Small_Weights.IMAGENET1K_V1))
        net = build(weights=weights if pretrained else None, stochastic_depth_prob=drop_path)
        if in_chans == 1:
            old = net.features[0][0]                   # Conv2d(3, 96, 4, stride 4)
            stem = nn.Conv2d(1, old.out_channels, old.kernel_size, stride=old.stride, bias=True)
            with torch.no_grad():
                stem.weight.copy_(old.weight.sum(dim=1, keepdim=True))
                stem.bias.copy_(old.bias)
            net.features[0][0] = stem
            mean, std = torch.tensor(self.IMAGENET_GREY_MEAN), torch.tensor(self.IMAGENET_GREY_STD)
        elif in_chans == 3:                            # the pretrained stem as it is
            mean = torch.tensor(self.IMAGENET_RGB_MEAN).view(3, 1, 1)
            std = torch.tensor(self.IMAGENET_RGB_STD).view(3, 1, 1)
        else:
            raise ValueError(f"in_chans must be 1 or 3, got {in_chans}")
        self.features = net.features                   # stem, 4 stages, 3 downsamplings
        self.norm = net.classifier[0]                  # pretrained LayerNorm2d(768)
        self.drop = nn.Dropout(dropout)
        self.pool = pool
        if "attn" in pool:
            self.attn = nn.Conv2d(768, 1, 1)           # one score per position
            nn.init.zeros_(self.attn.weight)
            nn.init.zeros_(self.attn.bias)
        self.taps = taps
        self._tap_parts = {2 * k for k in taps}        # indices in `features` of the tapped downsamplings
        self.head = nn.Linear(self.POOLS[pool] * 768 + sum(2 * self.TAP_WIDTHS[k] for k in taps), 1)
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("in_mean", mean)
        self.register_buffer("in_std", std)
        self.fixed_input_stats = pretrained            # see ResNet18Reg

        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.in_mean) / self.in_std
        # Even entries of `features` are the stem and the downsamplings (run as
        # they are); odd entries are the stages, checkpointed block by block.
        on = self.grad_checkpoint and self.training
        taps = []
        for i, part in enumerate(self.features):
            if i % 2:
                x = run_segments(list(part), x, on)
            elif i in self._tap_parts:                 # (LayerNorm2d, Conv2d): keep the normed map
                x = part[0](x)
                taps.append(x)
                x = part[1](x)
            else:
                x = part(x)
        f = self.norm(x)
        if self.pool == "avgmax":
            p = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        else:
            # weights in fp32: a softmax over ~1000 positions is too coarse in bfloat16
            w = self.attn(f).flatten(2).float().softmax(-1)          # (B, 1, HW)
            p = (f.flatten(2).float() * w).sum(-1)                   # (B, 768)
            if self.pool == "avgmax_attn":                           # avg, max, attn: all fp32
                p = torch.cat([f.mean((2, 3)).float(), f.amax((2, 3)).float(), p], dim=1)
        if taps:                                                     # stage 1..3 avg and max, fp32
            p = torch.cat([p.float()] + [v for t in taps
                                         for v in (t.float().mean((2, 3)), t.float().amax((2, 3)))], dim=1)
        return self.head(self.drop(p)).squeeze(1)

    def layer_id(self, name: str) -> int:
        """Depth of a backbone parameter: features.0 stem 0, features.1 stage 1, features.2-3 2, ..."""
        if name.startswith("features."):
            i = int(name.split(".")[1])
            return i if i < 2 else (i + 2) // 2
        if name.startswith(("norm.", "attn.")):
            return self.num_layers
        raise ValueError(f"no depth for parameter {name!r}")


class ConvNeXtV2TinyReg(nn.Module):
    """timm's ConvNeXt V2-Tiny as a one-logit regressor on grey pages.

    The same body as ConvNeXt-Tiny (stages 3-3-9-3, widths 96..768) plus
    Global Response Normalisation in every block, with weights from masked-
    autoencoder pretraining (FCMAE: the network learned to reconstruct
    hidden pixels), then fine-tuned on ImageNet-22k and -1k. Everything else
    follows ConvNeXtTinyReg: the stem takes one channel (timm's `in_chans=1`
    sums the RGB weights, as the other classes do), the pretrained final
    LayerNorm is kept, and the avg + max head gives one logit with tiny weights
    and the bias at logit(prior). Its input statistics are ImageNet's, the same
    grey values as the other pretrained nets.

    Only LayerNorm and GRN, which normalise each image on its own: micro-
    batching is exact. `drop_path` is timm's stochastic depth rate.
    `grad_checkpoint` checkpoints each block (run_segments).

    timm is imported here, not at the top of the file, so the other networks
    still build where timm is missing. `pretrained=False` (load_checkpoint)
    downloads nothing.
    """

    TIMM_NAME = "convnextv2_tiny.fcmae_ft_in22k_in1k"
    IMAGENET_GREY_MEAN = 0.449
    IMAGENET_GREY_STD = 0.226

    num_layers = 4

    def __init__(self, pretrained: bool = True, dropout: float = 0.0, drop_path: float = 0.1,
                 grad_checkpoint: bool = False, prior: float = 0.5):
        super().__init__()
        import timm

        net = timm.create_model(self.TIMM_NAME, pretrained=pretrained, in_chans=1,
                                drop_path_rate=drop_path)
        if not isinstance(net.norm_pre, nn.Identity):
            raise RuntimeError(f"{self.TIMM_NAME}: expected no norm_pre, the head norm is used instead")
        self.stem = net.stem                           # Conv2d(1, 96, 4, stride 4), LayerNorm2d
        self.stages = net.stages                       # 4 x (downsample, blocks)
        self.norm = net.head.norm                      # pretrained LayerNorm2d(768)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * 768, 1)
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("in_mean", torch.tensor(self.IMAGENET_GREY_MEAN))
        self.register_buffer("in_std", torch.tensor(self.IMAGENET_GREY_STD))
        self.fixed_input_stats = pretrained            # see ResNet18Reg

        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem((x - self.in_mean) / self.in_std)
        on = self.grad_checkpoint and self.training
        for stage in self.stages:                      # what timm's ConvNeXtStage.forward does
            x = run_segments(list(stage.blocks), stage.downsample(x), on)
        f = self.norm(x)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)

    def layer_id(self, name: str) -> int:
        """Depth of a backbone parameter: stem 0, stages.k k + 1 (with its downsampling), norm 4."""
        if name.startswith("stem."):
            return 0
        if name.startswith("stages."):
            return int(name.split(".")[1]) + 1
        if name.startswith("norm."):
            return self.num_layers
        raise ValueError(f"no depth for parameter {name!r}")


class ConvNeXtTinyIn22kReg(ConvNeXtV2TinyReg):
    """ConvNeXt-Tiny (V1, the same network as ConvNeXtTinyReg) with timm's
    ImageNet-22k pretrained, ImageNet-1k fine-tuned weights.

    Only the pretraining differs from ConvNeXtTinyReg (torchvision, ImageNet-1k
    only): 14 million photographs of 21841 classes instead of 1.3 million of
    1000. timm builds it with the same structure as ConvNeXt V2 (stem, stages,
    head norm), so everything else is inherited: one-channel stem with the
    RGB weights summed, avg + max head, checkpointing, `layer_id`.
    """

    TIMM_NAME = "convnext_tiny.fb_in22k_ft_in1k"


class ConvNeXtNanoReg(nn.Module):
    """timm's ConvNeXt-Nano (V1 blocks, no GRN) as a one-logit regressor on grey pages.

    The same block as ConvNeXt-Tiny (7x7 depthwise conv, LayerNorm, MLP, layer
    scale, stochastic depth), but a smaller body: stages 2-2-8-2 instead of
    3-3-9-3, widths 80..640 instead of 96..768, the MLP as 1x1 convolutions
    (timm's conv_mlp, the same arithmetic). 15.6M parameters instead of 28.6M,
    about half the compute. Weights: timm `convnext_nano.in12k_ft_in1k`,
    pretrained on ImageNet-12k and fine-tuned on ImageNet-1k.

    Everything else is ConvNeXtTinyReg, so that only the backbone changes: the
    stem takes one channel (timm's `in_chans=1` sums the RGB weights), the
    pretrained final LayerNorm is kept, the input statistics are ImageNet's
    grey values, and `pool` gives the same heads with the same arithmetic:
    'avgmax', 'attn' or 'avgmax_attn' (3 x 640), the attention conv zero-
    initialised, the attention weights in fp32. `layer_id` gives the same
    depths: stem 0, stage k with its downsampling k, norm and attn 4.

    Only LayerNorm: micro-batching is exact. `drop_path` is timm's stochastic
    depth rate, linear over the blocks from 0, as torchvision's. Grey only
    (in_chans 1), no multi-level taps. timm is imported here, as in the other
    timm classes; `pretrained=False` (load_checkpoint) downloads nothing.
    """

    TIMM_NAME = "convnext_nano.in12k_ft_in1k"
    WIDTH = 640                                        # channels of the last stage
    POOLS = {"avgmax": 2, "attn": 1, "avgmax_attn": 3}
    IMAGENET_GREY_MEAN = 0.449
    IMAGENET_GREY_STD = 0.226

    num_layers = 4

    def __init__(self, pretrained: bool = True, dropout: float = 0.0, drop_path: float = 0.1,
                 grad_checkpoint: bool = False, prior: float = 0.5, pool: str = "avgmax"):
        super().__init__()
        import timm

        if pool not in self.POOLS:
            raise ValueError(f"model.pool must be one of {sorted(self.POOLS)}, got {pool!r}")
        net = timm.create_model(self.TIMM_NAME, pretrained=pretrained, in_chans=1,
                                drop_path_rate=drop_path)
        if not isinstance(net.norm_pre, nn.Identity):
            raise RuntimeError(f"{self.TIMM_NAME}: expected no norm_pre, the head norm is used instead")
        self.stem = net.stem                           # Conv2d(1, 80, 4, stride 4), LayerNorm2d
        self.stages = net.stages                       # 4 x (downsample, blocks)
        self.norm = net.head.norm                      # pretrained LayerNorm2d(640)
        self.drop = nn.Dropout(dropout)
        self.pool = pool
        if "attn" in pool:
            self.attn = nn.Conv2d(self.WIDTH, 1, 1)    # one score per position
            nn.init.zeros_(self.attn.weight)
            nn.init.zeros_(self.attn.bias)
        self.head = nn.Linear(self.POOLS[pool] * self.WIDTH, 1)
        self.grad_checkpoint = grad_checkpoint
        self.register_buffer("in_mean", torch.tensor(self.IMAGENET_GREY_MEAN))
        self.register_buffer("in_std", torch.tensor(self.IMAGENET_GREY_STD))
        self.fixed_input_stats = pretrained            # see ResNet18Reg

        p = min(max(float(prior), 1e-3), 1 - 1e-3)
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.constant_(self.head.bias, math.log(p / (1 - p)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem((x - self.in_mean) / self.in_std)
        on = self.grad_checkpoint and self.training
        for stage in self.stages:                      # what timm's ConvNeXtStage.forward does
            x = run_segments(list(stage.blocks), stage.downsample(x), on)
        f = self.norm(x)
        if self.pool == "avgmax":
            p = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        else:                                          # as ConvNeXtTinyReg.forward
            w = self.attn(f).flatten(2).float().softmax(-1)          # (B, 1, HW)
            p = (f.flatten(2).float() * w).sum(-1)                   # (B, 640)
            if self.pool == "avgmax_attn":                           # avg, max, attn: all fp32
                p = torch.cat([f.mean((2, 3)).float(), f.amax((2, 3)).float(), p], dim=1)
        return self.head(self.drop(p)).squeeze(1)

    def layer_id(self, name: str) -> int:
        """Depth of a backbone parameter: stem 0, stages.k k + 1 (with its downsampling), norm and attn 4."""
        if name.startswith("stem."):
            return 0
        if name.startswith("stages."):
            return int(name.split(".")[1]) + 1
        if name.startswith(("norm.", "attn.")):
            return self.num_layers
        raise ValueError(f"no depth for parameter {name!r}")


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool | None = None) -> nn.Module:
    """The network the config describes. `pretrained=None` follows the config;
    load_checkpoint passes False, because the weights come from the checkpoint
    and prediction must not touch the network."""
    m = cfg["model"]
    arch = m.get("arch", "smallcnn")      # old configs have no arch key: they are all SmallCNN
    # grad_checkpoint (activation checkpointing) changes memory and speed, not
    # the result; a missing key (every older config and checkpoint) means off.
    gc = bool(m.get("grad_checkpoint", False))
    if m.get("taps") and arch not in ("convnext_tiny", "convnext_small"):
        raise ValueError(f"model.taps (multi-level head) is implemented for convnext_tiny/small only, not {arch!r}")
    if arch == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior, gc)
    if arch == "resnet18":
        use_pretrained = m.get("pretrained", False) if pretrained is None else pretrained
        return ResNet18Reg(use_pretrained, m.get("dropout", 0.0), prior, gc)
    if arch in ("convnext_tiny", "convnext_small"):
        use_pretrained = m.get("pretrained", False) if pretrained is None else pretrained
        # data.channels and model.pool are missing in configs before step 16: grey, avg + max;
        # model.taps (multi-level head) is missing before it: the last stage only
        return ConvNeXtTinyReg(use_pretrained, m.get("dropout", 0.0), m.get("drop_path", 0.1),
                               gc, prior, int(cfg["data"].get("channels", 1)),
                               m.get("pool", "avgmax"), m.get("taps") or (),
                               variant="small" if arch == "convnext_small" else "tiny")
    if arch in ("convnextv2_tiny", "convnext_tiny_in22k"):
        use_pretrained = m.get("pretrained", False) if pretrained is None else pretrained
        cls = ConvNeXtV2TinyReg if arch == "convnextv2_tiny" else ConvNeXtTinyIn22kReg
        return cls(use_pretrained, m.get("dropout", 0.0), m.get("drop_path", 0.1), gc, prior)
    if arch == "convnext_nano":
        use_pretrained = m.get("pretrained", False) if pretrained is None else pretrained
        if int(cfg["data"].get("channels", 1)) != 1:
            raise ValueError("model.arch convnext_nano takes grey input only (data.channels: 1)")
        return ConvNeXtNanoReg(use_pretrained, m.get("dropout", 0.0), m.get("drop_path", 0.1),
                               gc, prior, m.get("pool", "avgmax"))
    raise ValueError(f"unknown model.arch: {arch!r}")


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
