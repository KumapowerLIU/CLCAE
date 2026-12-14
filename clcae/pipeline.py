"""Single-image inversion and cached editing with the published checkpoints."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from .config import PACKAGE, load_config
from .data import image_transform
from .editing import CAR, FACE, InterfaceGAN
from .models import AFPSP, Codes


@dataclass(frozen=True)
class Inversion:
    """Reuse for edits of one image with the same model, mean and noise buffers."""

    centered: Tensor
    codes: Codes
    reference: Tensor
    owner: object


def to_image(rgb: Tensor) -> Image.Image:
    """Match the reference float32 to uint8 conversion, including truncation."""
    if rgb.ndim != 4 or rgb.shape[:2] != (1, 3):
        raise ValueError("Expected 1×3×H×W RGB")
    pixels = rgb[0].detach().cpu().permute(1, 2, 0).numpy()
    return Image.fromarray((((pixels + 1) / 2).clip(0, 1) * 255).astype("uint8"))


class CLCAE:
    """Inference-only API. Use the training module for losses and gradients."""

    def __init__(self, model: AFPSP, domain: str, mean_image: str | Path):
        self.model = model.eval().requires_grad_(False)
        self.domain = domain
        self.device = next(model.parameters()).device
        self.transform = image_transform(domain)
        self.mean = self._input(mean_image)
        self.directions = FACE if domain == "ffhq" else CAR
        self._owner = object()
        self._assets = {}

    @classmethod
    def from_pretrained(
        cls,
        domain: str,
        *,
        checkpoint: str | Path | None = None,
        weights_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        mean_image: str | Path | None = None,
        mean_latent: str | Path | None = None,
    ) -> "CLCAE":
        opts = load_config(domain)
        directory = Path(weights_dir or os.environ.get("CLCAE_WEIGHTS", "weights")).expanduser()
        ckpt = Path(checkpoint).expanduser() if checkpoint else directory / opts.checkpoint
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Missing {ckpt}. Supply checkpoint= or run python scripts/download.py {domain}"
            )
        opts.checkpoint_path_af = str(ckpt)
        if mean_latent is not None:
            opts.avg_latent_root = str(mean_latent)
        model = AFPSP(opts)
        model.load_weights()
        if mean_latent is not None:
            model.set_mean(torch.from_numpy(np.load(mean_latent, allow_pickle=False)))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model.to(device), domain, mean_image or opts.avg_image_root)

    def _input(self, image: Image.Image | str | Path) -> Tensor:
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        return self.transform(rgb).unsqueeze(0).to(self.device)

    def _asset(self, name: str):
        if name not in self._assets:
            path = PACKAGE / "assets" / self.domain / f"{name}.pt"
            self._assets[name] = torch.load(path, map_location=self.device, weights_only=True)
        return self._assets[name]

    @torch.no_grad()
    def invert(self, image: Image.Image | str | Path) -> Inversion:
        centered = self._input(image) - self.mean
        codes = self.model.encode(centered)
        ref = self.model.decoder.feature_at(codes.w_plus, self.model.idx_k)
        return Inversion(centered, codes, ref, self._owner)

    @torch.no_grad()
    def render(
        self,
        source: Inversion,
        attribute: str | None = None,
        factor: float | None = None,
        *,
        branch: str = "full",
        resize: bool = False,
    ) -> Tensor:
        """Return normalized RGB. Branches w and w+ are unedited reconstruction baselines."""
        if source.owner is not self._owner:
            raise ValueError("This inversion belongs to a different model")
        if branch not in ("w", "w+", "full") or (attribute is not None and branch != "full"):
            raise ValueError("Choose full for editing, or w / w+ / full for reconstruction")
        model = self.model
        codes = source.codes
        latent, feature = codes.w_plus, codes.feature
        if attribute is not None:
            if factor is not None and not math.isfinite(factor):
                raise ValueError("Expected a finite editing factor")
            direction = self.directions.get(attribute.lower())
            if direction is None:
                raise ValueError(f"Choose a {self.domain} edit from {', '.join(self.directions)}")
            if isinstance(direction, InterfaceGAN):
                offset = direction.offset(self._asset(direction.name), factor)
                edited = model.encode(source.centered, offset)
                latent, feature = edited.w_plus, edited.feature
            else:
                pca = self._asset("cars_pca" if self.domain == "car" else "ffhq_pca")
                latent = direction.apply(codes.w_plus, pca, factor)
            # Add then subtract, preserving the FP32 evaluation order.
            feature = feature + model.decoder.feature_at(latent, model.idx_k) - source.reference
        rgb = model.decoder(
            [codes.w if branch == "w" else latent],
            input_is_latent=True,
            randomize_noise=False,
            features_in=model.injection(feature) if branch == "full" else None,
            feature_scale=1.0,
        )[0]
        return model.frame(rgb, resize=resize)

    def reconstruct(
        self, source: Inversion, *, branch: str = "full", resize: bool = False
    ) -> Image.Image:
        return to_image(self.render(source, branch=branch, resize=resize))

    def edit(
        self,
        source: Inversion,
        attribute: str,
        factor: float | None = None,
        *,
        resize: bool = False,
    ) -> Image.Image:
        return to_image(self.render(source, attribute, factor, resize=resize))
