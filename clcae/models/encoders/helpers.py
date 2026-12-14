"""IR / IR-SE blocks adapted from TreB1eN/InsightFace_Pytorch."""

from typing import NamedTuple

import torch
from torch import Tensor, nn


class Bottleneck(NamedTuple):
    in_channel: int
    depth: int
    stride: int


def get_blocks(num_layers: int) -> list[list[Bottleneck]]:
    counts = {50: (3, 4, 14, 3), 100: (3, 13, 30, 3), 152: (3, 8, 36, 3)}
    if num_layers not in counts:
        raise ValueError(f"Invalid IR backbone depth {num_layers}")
    blocks = []
    in_channel = 64
    for depth, count in zip((64, 128, 256, 512), counts[num_layers], strict=True):
        stage = [Bottleneck(in_channel, depth, 2)]
        stage.extend(Bottleneck(depth, depth, 1) for _ in range(count - 1))
        blocks.append(stage)
        in_channel = depth
    return blocks


def l2_norm(input: Tensor, axis: int = 1) -> Tensor:
    return input / torch.norm(input, 2, axis, True)


class SEModule(nn.Module):
    def __init__(self, channels: int, reduction: int):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        weights = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        return x * self.sigmoid(weights)


class IRBlock(nn.Module):
    def __init__(self, in_channel: int, depth: int, stride: int, *, se: bool):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = nn.MaxPool2d(1, stride)
        else:
            self.shortcut_layer = nn.Sequential(
                nn.Conv2d(in_channel, depth, 1, stride, bias=False),
                nn.BatchNorm2d(depth),
            )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(in_channel),
            nn.Conv2d(in_channel, depth, 3, 1, 1, bias=False),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, 3, stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        )
        if se:
            self.res_layer.append(SEModule(depth, 16))

    def forward(self, x: Tensor) -> Tensor:
        shortcut = self.shortcut_layer(x)
        return self.res_layer(x) + shortcut


def ir_stem(channels: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, 64, 3, 1, 1, bias=False),
        nn.BatchNorm2d(64),
        nn.PReLU(64),
    )


def ir_body(num_layers: int, mode: str) -> nn.Sequential:
    if mode not in {"ir", "ir_se"}:
        raise ValueError(f"Unknown IR backbone mode {mode}")
    return nn.Sequential(
        *(
            IRBlock(*block, se=mode == "ir_se")
            for stage in get_blocks(num_layers)
            for block in stage
        )
    )
