"""Image and latent towers from the first training stage."""

import math
from argparse import Namespace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .base import BaseNetwork
from .checkpoints import read_weights, state_dict
from .encoders.projection_head import Projection
from .encoders.psp_encoders import GradualStyleEncoder
from .encoders.transformer import TransformerEncoderLayer


class ImageEncoder(BaseNetwork):
    def __init__(self, opts: Namespace):
        super().__init__()
        self.opts = opts
        self.encoder = GradualStyleEncoder(50, "ir_se", opts)
        dim = opts.image_embedding_dim
        self.image_projection = Projection(dim, dim, dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def load_weights(self, model_path: str | Path | None = None) -> None:
        path = model_path or self.opts.checkpoint_path_image
        if path:
            self.load_state_dict(state_dict(read_weights(path)), strict=True)
        elif self.opts.load_pretrain_image_encoder:
            weights = state_dict(read_weights(self.opts.ir_se50))
            if self.opts.label_nc:
                weights = {k: v for k, v in weights.items() if "input_layer" not in k}
            if not weights.keys() & self.encoder.state_dict().keys():
                raise ValueError("No IR-SE50 weights matched the image encoder")
            self.encoder.load_state_dict(weights, strict=False)

    def forward(self, x: Tensor, x_avg: Tensor) -> tuple[Tensor, Tensor]:
        embedding = self.image_projection(self.encoder(x - x_avg))
        if self.opts.use_norm:
            embedding = F.normalize(embedding, dim=-1)
        return embedding, self.logit_scale.exp()


class LatentEncoder(BaseNetwork):
    def __init__(self, opts: Namespace):
        super().__init__()
        self.opts = opts
        dim = opts.latent_embedding_dim
        self.pos_embedding = nn.Parameter(torch.randn(1, opts.num_latent, dim))
        self.coarse = TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=1024)
        self.medium = TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=1024)
        self.fine = TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=1024)
        self.latent_projection = Projection(dim, dim, dim)

    def load_weights(self, model_path: str | Path | None = None) -> None:
        path = model_path or self.opts.checkpoint_path_latent
        if path:
            self.load_state_dict(state_dict(read_weights(path)), strict=True)

    def forward(self, x: Tensor, x_avg: Tensor, return_all: bool = False):
        centered = (x - x_avg).transpose(0, 1)
        coarse = self.coarse(centered, pos=self.pos_embedding)
        medium = self.medium(coarse, pos=self.pos_embedding)
        fine = self.fine(medium, pos=self.pos_embedding).transpose(0, 1).squeeze(1)
        embedding = self.latent_projection(fine)
        if return_all:
            return fine, coarse.transpose(0, 1), medium.transpose(0, 1)
        return F.normalize(embedding, dim=-1) if self.opts.use_norm else embedding
