"""The released foundation W, per-layer W+ and spatial feature model."""

from argparse import Namespace
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn

from .base import BaseNetwork
from .checkpoints import initialize_backbone, read_weights, state_dict
from .encoders.psp_encoders import GradualStyleEncoder
from .stylegan2.model import Generator


class Codes(NamedTuple):
    w: Tensor
    w_plus: Tensor
    feature: Tensor


class InversionOutput(NamedTuple):
    image: Tensor
    w_plus: Tensor
    w: Tensor
    feature: Tensor
    target_feature: Tensor
    w_plus_image: Tensor
    w_image: Tensor


class AFPSP(BaseNetwork):
    """Train all reconstruction branches. Parameter names match the original weights."""

    def __init__(self, opts: Namespace):
        super().__init__()
        self.opts = opts
        self.encoder = GradualStyleEncoder(50, "ir_se", opts, for_image=False, for_feature=True)
        self.decoder = Generator(opts.output_size, 512, 8)
        self.face_pool = nn.AdaptiveAvgPool2d((256, 256))
        self.n_styles = self.decoder.n_latent
        self.num_layers = self.decoder.num_layers
        self.idx_k = 5 if opts.idx_k is None else opts.idx_k
        # The release stores the mean separately. It must move with the model
        # without adding a required key to old state dictionaries.
        self.register_buffer("latent_avg", None, persistent=False)

    def load_weights(self) -> None:
        opts = self.opts
        if opts.checkpoint_path_af:
            ck = read_weights(opts.checkpoint_path_af)
            self.load_state_dict(state_dict(ck), strict=True)
            mean = ck.get("latent_avg")
            if mean is None:
                mean = torch.from_numpy(np.load(opts.avg_latent_root, allow_pickle=False))
        else:
            initialize_backbone(
                self.encoder, read_weights(opts.contrastive_model_image), opts.encoder_init
            )
            ck = read_weights(opts.stylegan_weights)
            self.decoder.load_state_dict(ck["g_ema"], strict=True)
            mean = ck["latent_avg"]
        self.set_mean(mean)

    def set_mean(self, mean: Tensor) -> None:
        if mean.numel() != 512 or not torch.isfinite(mean).all():
            raise ValueError("Expected one finite 512-dimensional W mean")
        self.latent_avg = mean.detach().reshape(1, 512).to(next(self.parameters()))

    def encode(self, centered: Tensor, offset: Tensor | None = None) -> Codes:
        if self.latent_avg is None:
            raise RuntimeError("Load a checkpoint and its W mean before encoding")
        delta, base, feature = self.encoder(centered, edit_offset=offset, no_res=self.opts.no_res)
        w = base + self.latent_avg.repeat(base.shape[0], 1)
        w = w.unsqueeze(1).repeat(1, self.n_styles, 1)
        return Codes(w, delta.squeeze(2) + w, feature)

    def injection(self, feature: Tensor) -> list[Tensor | None]:
        layers = [None] * (self.num_layers + 1)
        layers[self.idx_k] = feature
        return layers

    def frame(self, image: Tensor, resize: bool = False) -> Tensor:
        if resize:
            image = self.face_pool(image)
        if self.opts.dataset_type == "car_encode_inversion":
            margin = image.size(-2) // 8
            return image[:, :, margin:-margin, :]
        return image

    def forward(
        self,
        x: Tensor,
        x_avg: Tensor,
        resize: bool = True,
        randomize_noise: bool = True,
        return_latents: bool = False,
        return_features: bool = False,
        interation: float = 0.0,
        edit_offset: Tensor | None = None,
    ):
        # 'interation' is the spelling used by the original training caller.
        centered = x - x_avg
        codes = self.encode(centered, edit_offset)
        decode = {"input_is_latent": True, "randomize_noise": randomize_noise}
        feature = codes.feature
        if edit_offset is not None:
            base = self.encode(centered)
            _, before = self.decoder([base.w_plus], return_features=True, **decode)
            _, after = self.decoder([codes.w_plus], return_features=True, **decode)
            feature = feature + after[self.idx_k] - before[self.idx_k]
        # Preserve decode order for training noise, and stop gradients through
        # the matching target only. Gradients still flow through generated RGB.
        image, layers = self.decoder(
            [codes.w_plus],
            features_in=self.injection(feature),
            feature_scale=min(1.0, interation),
            return_features=True,
            **decode,
        )
        target = layers[self.idx_k].detach()
        image = self.frame(image, resize)
        if return_latents:
            return image, codes.w_plus
        if not return_features:
            return image
        w_plus_image = self.decoder([codes.w_plus], **decode)[0]
        w_image = self.decoder([codes.w], **decode)[0]
        return InversionOutput(
            image,
            codes.w_plus,
            codes.w,
            codes.feature,
            target,
            self.frame(w_plus_image, resize),
            self.frame(w_image, resize),
        )
