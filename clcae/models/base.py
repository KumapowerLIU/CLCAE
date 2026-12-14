"""Initialization used by the two training stages.

Adapted from the original models/base_network.py, copyright (C) 2019 NVIDIA
Corporation. CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/
"""

from torch import nn


def _initialize(module: nn.Module) -> None:
    # Keep the original traversal and class-name matching, including EqualLinear.
    name = type(module).__name__
    weight = getattr(module, "weight", None)
    bias = getattr(module, "bias", None)
    if "BatchNorm2d" in name or "LayerNorm" in name:
        if weight is not None:
            nn.init.normal_(weight, 1.0, 0.02)
        if bias is not None:
            nn.init.zeros_(bias)
    elif weight is not None and "Linear" in name:
        nn.init.trunc_normal_(weight, std=0.02)
    elif weight is not None and "Conv" in name:
        nn.init.normal_(weight, 0.0, 0.02)
        if bias is not None:
            nn.init.zeros_(bias)


class BaseNetwork(nn.Module):
    def init_weights(self) -> None:
        self.apply(_initialize)
