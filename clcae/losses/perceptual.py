"""Frozen auxiliary networks for CLCAE inversion."""

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision import models


def _weights(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


class LPIPS(nn.Module):
    """AlexNet, LPIPS v0.1. Keep the CLCAE activation normalization and reduction."""

    url = "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/alex.pth"
    layers = (2, 5, 8, 10, 12)

    def __init__(self, alexnet_weights=None, lpips_weights=None):
        super().__init__()
        if alexnet_weights:
            alex = models.alexnet(weights=None)
            alex.load_state_dict(_weights(alexnet_weights))
        else:
            alex = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        self.features = alex.features[: self.layers[-1]]
        self.linear = nn.ModuleList(
            nn.Conv2d(c, 1, 1, bias=False) for c in (64, 192, 384, 256, 256)
        )
        state = (
            _weights(lpips_weights)
            if lpips_weights
            else torch.hub.load_state_dict_from_url(self.url, map_location="cpu", weights_only=True)
        )
        self.linear.load_state_dict(
            {f"{i}.weight": state[f"lin{i}.model.1.weight"] for i in range(len(self.linear))}
        )
        self.register_buffer("mean", torch.tensor([-0.030, -0.088, -0.188])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.458, 0.448, 0.450])[None, :, None, None])
        self.requires_grad_(False).eval()

    def encode(self, x: Tensor) -> list[Tensor]:
        out = []
        x = (x - self.mean) / self.std
        for i, layer in enumerate(self.features, start=1):
            x = layer(x)
            if i in self.layers:
                norm = torch.sqrt(torch.sum(x**2, dim=1, keepdim=True))
                out.append(x / (norm + 1e-10))
        return out

    def forward(self, prediction: Tensor, target_features: list[Tensor]) -> Tensor:
        distances = [
            layer((x - y) ** 2).mean((2, 3), keepdim=True)
            for layer, x, y in zip(
                self.linear, self.encode(prediction), target_features, strict=True
            )
        ]
        return torch.cat(distances).sum() / len(prediction)


class Similarity(nn.Module):
    """IR-SE50 cosine identity on faces or MoCo v2 cosine similarity on cars."""

    def __init__(self, *, ir_se50=None, moco=None):
        super().__init__()
        if bool(ir_se50) == bool(moco):
            raise ValueError("Provide either IR-SE50 or MoCo weights.")
        self.is_face = bool(ir_se50)
        if self.is_face:
            from clcae.models.encoders.model_irse import Backbone

            self.network = Backbone(input_size=112, num_layers=50, drop_ratio=0.6, mode="ir_se")
            self.network.load_state_dict(_weights(ir_se50))
        else:
            network = models.resnet50(weights=None)
            network.fc = nn.Identity()
            state = _weights(moco)["state_dict"]
            prefix = "module.encoder_q."
            network.load_state_dict(
                {
                    name.removeprefix(prefix): value
                    for name, value in state.items()
                    if name.startswith(prefix) and not name.startswith(prefix + "fc")
                }
            )
            self.network = nn.Sequential(*list(network.children())[:-1])
        self.requires_grad_(False).eval()

    def encode(self, image: Tensor) -> Tensor:
        if self.is_face:
            region = image[:, :, 35:223, 32:220]
            return self.network(F.adaptive_avg_pool2d(region, (112, 112)))
        resized = F.interpolate(image, size=224, mode="nearest")
        return F.normalize(self.network(resized), dim=1).flatten(1)

    def forward(self, prediction: Tensor, target_features: Tensor) -> tuple[Tensor, Tensor]:
        features = self.encode(prediction)
        # Match the order of per-example dot products and sums in the original loss.
        scores = [a.dot(b) for a, b in zip(features, target_features, strict=True)]
        return sum(1 - score for score in scores) / len(scores), torch.stack(scores)
