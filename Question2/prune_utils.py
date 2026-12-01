"""Pruning helpers: structural channel pruning/reconstruction, equivalence check, size metrics."""
import copy

import torch
import torch.nn as nn

from common import blocks


# ----------------------------------------------------------------------- metrics
def count_params(model):
    ps = list(model.parameters())
    return sum(p.numel() for p in ps), sum(int((p != 0).sum()) for p in ps)


def weight_sparsity(model):
    """Fraction of exact zeros among Conv/Linear weights (the prunable tensors)."""
    z = n = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            z += int((m.weight == 0).sum())
            n += m.weight.numel()
    return z / n


@torch.no_grad()
def count_macs(model, size=(1, 3, 32, 32)):
    """Dense multiply-accumulates of Conv/Linear layers for one image (zeros are NOT skipped)."""
    model = copy.deepcopy(model).cpu().eval()
    total = [0]

    def hook(m, _inp, out):
        if isinstance(m, nn.Conv2d):
            total[0] += (out.numel() // out.shape[0]) * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            total[0] += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model(torch.zeros(size))
    for h in hs:
        h.remove()
    return total[0]


# ----------------------------------------------------------------------- structured pruning
def prune_channels(model, keep, criterion="l1"):
    """Physically remove the least important INTERNAL channels of every residual block.

    Per block:  conv1 (out channels cut) -> bn1 (cut) -> conv2 (matching input channels cut).
    Block output channels / the skip path / downsample convs are NOT touched, because the residual
    add requires identical channel counts on both branches. Returns (new_model, kept_indices).
    """
    model = copy.deepcopy(model).cpu().eval()
    kept = []
    for blk, k in zip(blocks(model), keep):
        c1, bn1, c2 = blk.conv1, blk.bn1, blk.conv2
        k = max(1, min(k, c1.out_channels))
        score = c1.weight.detach().abs().sum((1, 2, 3))                 # filter L1 norm
        if criterion == "bn":
            score = bn1.weight.detach().abs()                           # |BN gamma|
        idx = torch.sort(torch.topk(score, k).indices).values

        n1 = nn.Conv2d(c1.in_channels, k, 3, c1.stride, 1, bias=False)
        n1.weight = nn.Parameter(c1.weight.detach()[idx].clone())
        nb = nn.BatchNorm2d(k)
        nb.weight = nn.Parameter(bn1.weight.detach()[idx].clone())
        nb.bias = nn.Parameter(bn1.bias.detach()[idx].clone())
        nb.running_mean = bn1.running_mean[idx].clone()
        nb.running_var = bn1.running_var[idx].clone()
        n2 = nn.Conv2d(k, c2.out_channels, 3, 1, 1, bias=False)
        n2.weight = nn.Parameter(c2.weight.detach()[:, idx].clone())
        blk.conv1, blk.bn1, blk.conv2 = n1, nb, n2
        kept.append(idx)
    model.mids = [b.conv1.out_channels for b in blocks(model)]
    return model, kept


@torch.no_grad()
def verify_equivalence(before, after, kept, n=16, tol=1e-4):
    """The rebuilt small model must equal the big model with the removed channels MASKED to zero.
    This proves the reconstruction (index bookkeeping across conv1/bn1/conv2) is correct."""
    ref = copy.deepcopy(before).cpu().eval()
    for blk, idx in zip(blocks(ref), kept):
        mask = torch.zeros(1, blk.conv1.out_channels, 1, 1)
        mask[:, idx] = 1
        blk.relu1.register_forward_hook(lambda m, i, o, mask=mask: o * mask)
    x = torch.randn(n, 3, 32, 32)
    diff = (ref(x) - after.cpu().eval()(x)).abs().max().item()
    assert diff < tol, f"structured reconstruction mismatch: max logit diff {diff:.3e}"
    return diff
