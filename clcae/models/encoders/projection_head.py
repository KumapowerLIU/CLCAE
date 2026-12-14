"""Projection head shared by the contrastive image and latent encoders."""

from torch import Tensor, nn


class Projection(nn.Module):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, use_bn: bool = True):
        super().__init__()
        self.lin1 = nn.Linear(n_in, n_hidden, bias=not use_bn)
        self.bn = nn.BatchNorm1d(n_hidden) if use_bn else nn.Identity()
        self.relu = nn.ReLU()
        self.lin2 = nn.Linear(n_hidden, n_out, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(self.relu(self.bn(self.lin1(x))))
