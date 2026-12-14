"""Symmetric contrastive learning for stage one and its frozen stage-two teacher."""

from argparse import Namespace

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F


class ClipLoss(nn.Module):
    """Gather detached negatives in stage one. Stage two keeps negatives local."""

    def __init__(self, *, rank: int = 0, world_size: int = 1, cache_labels: bool = False):
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.cache_labels = cache_labels
        self.register_buffer("labels", torch.empty(0, dtype=torch.long), persistent=False)

    def _gather(self, values: Tensor) -> Tensor:
        parts = [torch.empty_like(values) for _ in range(self.world_size)]
        dist.all_gather(parts, values.detach())
        # Preserve the legacy gradient convention: only this rank's features
        # participate in backward, while the full matrix contributes to the loss.
        parts[self.rank] = values
        return torch.cat(parts)

    def forward(self, image: Tensor, latent: Tensor, scale: Tensor) -> Tensor:
        if self.world_size > 1:
            image, latent = self._gather(image), self._gather(latent)
            i2w = scale * image @ latent.T
            w2i = i2w.T
        else:
            i2w = scale * image @ latent.T
            w2i = scale * latent @ image.T
        labels = self.labels
        if labels.numel() != len(image) or labels.device != image.device:
            labels = torch.arange(len(image), device=image.device)
            if self.cache_labels:
                self.labels = labels
        return (F.cross_entropy(i2w, labels) + F.cross_entropy(w2i, labels)) / 2


class ContrastiveID(nn.Module):
    """Compare G(w) with w via the frozen pair of stage-one encoders."""

    def __init__(self, opts: Namespace):
        super().__init__()
        from clcae.models import ImageEncoder, LatentEncoder

        self.image = ImageEncoder(opts)
        self.latent = LatentEncoder(opts)
        self.image.load_weights(opts.contrastive_model_image)
        self.latent.load_weights(opts.contrastive_model_latent)
        self.loss = ClipLoss()
        self.requires_grad_(False).eval()

    def forward(self, image_w: Tensor, image_avg: Tensor, w: Tensor, w_avg: Tensor) -> Tensor:
        # Freeze parameters, but keep the gradient to both encoder inputs.
        average = w_avg.reshape(1, 1, 512).expand(w.shape[0], -1, -1)
        features, scale = self.image(image_w, image_avg)
        return self.loss(features, self.latent(w, average), scale)
