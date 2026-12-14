"""Preset coordinates match the active legacy editing entrypoints."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class InterfaceGAN:
    name: str
    factor: float = 1.0

    def offset(self, vector: Tensor, factor: float | None) -> Tensor:
        # pose.pt contains 18 layers. The original encoder edits the shared W
        # using only the first row, before predicting all W+ offsets.
        if vector.ndim == 3:
            vector = vector[:, 0]
        return vector * (self.factor if factor is None else factor)


@dataclass(frozen=True)
class GANSpace:
    component: int
    start: int
    end: int
    target: float

    def apply(
        self, w_plus: Tensor, pca: Mapping[str, Tensor], target: float | None = None
    ) -> Tensor:
        """Move selected layers to a target measured from the first W+ row."""
        axis = pca["comp"][self.component].flatten()
        scale = pca["std"][self.component]
        centered = w_plus[:, 0] - pca["mean"]
        current = (centered * axis).sum(dim=-1, keepdim=True) / scale
        delta = ((self.target if target is None else target) - current) * axis * scale
        offsets = torch.zeros_like(w_plus)
        offsets[:, self.start : self.end] = delta[:, None]
        return w_plus + offsets


FACE = {
    **{name: InterfaceGAN(name) for name in ("age", "smile", "pose")},
    "eyes": GANSpace(54, 7, 8, 20),
    "beard": GANSpace(58, 7, 9, 20),
    "lip": GANSpace(34, 10, 11, 20),
    "white_hair": GANSpace(57, 7, 10, -24),
}

CAR = {
    "viewpoint1": GANSpace(0, 0, 5, 2),
    "viewpoint2": GANSpace(0, 0, 5, -2),
    "cube": GANSpace(16, 3, 6, 25),
    "color": GANSpace(22, 9, 11, -27),
    "grass": GANSpace(41, 9, 11, -18),
}
