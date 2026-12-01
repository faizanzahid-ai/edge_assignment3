"""Small model statistics helpers used by pruning and benchmarking."""
import torch
import torch.nn as nn


def count_params(model):
    params = [p.detach() for p in model.parameters()]
    total = sum(p.numel() for p in params)
    nonzero = sum(torch.count_nonzero(p).item() for p in params)
    return total, nonzero


def weight_sparsity(model):
    weights = [p.detach() for p in model.parameters() if p.ndim > 1]
    total = sum(p.numel() for p in weights)
    return 0.0 if not total else 1.0 - sum(torch.count_nonzero(p).item() for p in weights) / total


def count_macs(model, input_shape=(1, 3, 32, 32)):
    macs = 0

    def hook(module, inputs, output):
        nonlocal macs
        if isinstance(module, nn.Conv2d):
            macs += output.numel() * (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        elif isinstance(module, nn.Linear):
            macs += output.numel() * module.in_features

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        with torch.no_grad():
            model(torch.zeros(input_shape))
    finally:
        for handle in hooks:
            handle.remove()
    return macs
