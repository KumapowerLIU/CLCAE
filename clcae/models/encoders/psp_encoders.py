"""Shared IR-SE image backbone and CLCAE W, W+ and spatial prediction heads."""

import math
from argparse import Namespace
from itertools import accumulate

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..stylegan2.model import EqualLinear
from .helpers import get_blocks, ir_body, ir_stem
from .transformer import CrossAttention


def _strided_convs(in_c: int, out_c: int, count: int) -> nn.Sequential:
    layers = []
    for _ in range(count):
        layers.extend((nn.Conv2d(in_c, out_c, 3, 2, 1), nn.LeakyReLU()))
        in_c = out_c
    return nn.Sequential(*layers)


class GradualStyleBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, spatial: int):
        super().__init__()
        self.out_c = out_c
        self.convs = _strided_convs(in_c, out_c, int(math.log2(spatial)))
        self.linear = EqualLinear(out_c, out_c, lr_mul=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(self.convs(x).view(-1, self.out_c))


class GradualFeatureBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, spatial_input: int, spatial_out: int):
        super().__init__()
        depth = int(math.log2(spatial_input)) - int(math.log2(spatial_out))
        self.convs = _strided_convs(in_c, out_c, depth)

    def forward(self, x: Tensor) -> Tensor:
        return self.convs(x)


class Decoder(nn.Module):
    """Latent-to-spatial decoder used only for the original no_res ablation."""

    def __init__(self, in_c: int, out_c: int, deconv_nums: int):
        super().__init__()
        layers = []
        for _ in range(deconv_nums):
            layers.extend(
                (
                    nn.ConvTranspose2d(in_c, out_c, 3, 2, 1, output_padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(True),
                )
            )
            in_c = out_c
        self.model = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)


def _cross_attention() -> CrossAttention:
    return CrossAttention(d_model=512, nhead=4, dim_feedforward=1024)


def _upsample_add(x: Tensor, lateral: Tensor) -> Tensor:
    return F.interpolate(x, size=lateral.shape[-2:], mode="bilinear", align_corners=True) + lateral


class GradualStyleEncoder(nn.Module):
    """The contrastive stage uses W alone. Inversion predicts all three outputs.

    The W head is kept in a one-element ModuleList for the published
    ``encoder.styles.0.*`` keys. Resolution determines the number of styles:
    18 for FFHQ, 16 for cars, regardless of the legacy n_styles option.
    """

    coarse_ind = 2
    middle_ind = 6

    def __init__(
        self,
        num_layers: int,
        mode: str = "ir",
        opts: Namespace | None = None,
        for_image: bool = True,
        for_feature: bool = True,
        for_ww: bool = True,
    ):
        super().__init__()
        if opts is None:
            raise ValueError("GradualStyleEncoder needs the model options")
        self.opts = opts
        self.image_encoder = for_image
        self.for_feature = for_feature
        self.for_ww = for_ww
        self.input_layer = ir_stem(opts.input_nc)
        self.body = ir_body(num_layers, mode)
        # Ends of the last three stages (6, 20 and 23 for IR-SE-50).
        self.taps = tuple(accumulate(map(len, get_blocks(num_layers))))[1:]
        self.style_count = 2 * int(math.log2(opts.output_size)) - 2
        self.styles = nn.ModuleList([GradualStyleBlock(512, 512, 16)])
        if not for_image:
            if for_feature:
                self._build_feature_head()
            self.styles_others = nn.ModuleList()
            self.cross_attention = nn.ModuleList()
            if for_ww:
                sizes = [16] * self.coarse_ind + [32] * (self.middle_ind - self.coarse_ind)
                sizes += [64] * (self.style_count - 1 - self.middle_ind)
                self.styles_others.extend(GradualStyleBlock(512, 512, size) for size in sizes)
                if not opts.no_w_attention:
                    self.cross_attention.extend(_cross_attention() for _ in range(self.style_count))
        # Retain the lateral weights even for stage one to load both checkpoint formats.
        self.latlayer1 = nn.Conv2d(256, 512, 1)
        self.latlayer2 = nn.Conv2d(128, 512, 1)

    def _build_feature_head(self) -> None:
        if self.opts.no_feature_attention:
            self.content_layer = nn.Sequential(
                nn.Conv2d(512, 512, 3, 2, 1, bias=False),
                nn.BatchNorm2d(512),
                nn.PReLU(512),
                nn.Conv2d(512, 512, 3, 2, 1, bias=False),
                nn.BatchNorm2d(512),
            )
        else:
            if self.opts.no_res:
                self.decoder = Decoder(512, 512, 6)
            self.content_layer = GradualFeatureBlock(512, 512, 64, 16)
            self.feature_cross_attention = _cross_attention()

    def _backbone(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        levels = []
        x = self.input_layer(x)
        for i, block in enumerate(self.body, start=1):
            x = block(x)
            if i in self.taps:
                levels.append(x)
        return levels[0], levels[1], levels[2]

    def _spatial_feature(self, x: Tensor, base: Tensor, query: Tensor, no_res: bool) -> Tensor:
        if self.opts.no_feature_attention:
            return self.content_layer(x)
        batch, channels, height, width = x.shape
        spatial = x.flatten(2).permute(2, 0, 1)
        memory = query
        if no_res:
            decoded = self.decoder(base.unsqueeze(-1).unsqueeze(-1))
            memory = decoded.flatten(2).permute(2, 0, 1)
        feature = self.feature_cross_attention(spatial, memory, no_res=no_res)
        feature = feature.permute(1, 0, 2).transpose(-2, -1).contiguous()
        feature = feature.view(batch, channels, height, width)
        if self.opts.dataset_type == "car_encode_inversion":
            # The generator is square. Restore the two bands before downsampling.
            border = (width - height) // 2
            feature = F.pad(feature, (0, 0, border, border))
        return self.content_layer(feature)

    def forward(
        self, x: Tensor, edit_offset: Tensor | None = None, no_res: bool = False
    ) -> Tensor | tuple[Tensor | None, Tensor, Tensor | None]:
        c1, c2, c3 = self._backbone(x)
        base = self.styles[0](c3)
        if self.image_encoder:
            return base

        if edit_offset is not None:
            # A direction saved as [1, L, 512] still edits just the foundation W.
            if edit_offset.ndim == 3:
                edit_offset = edit_offset[:, 0, :]
            base = base + edit_offset
        if not self.for_ww:
            return None, base, None

        styles = [base]
        for i in range(self.coarse_ind):
            styles.append(self.styles_others[i](c3))
        middle = _upsample_add(c3, self.latlayer1(c2))
        for i in range(self.coarse_ind, self.middle_ind):
            styles.append(self.styles_others[i](middle))
        fine = _upsample_add(middle, self.latlayer2(c1))
        for i in range(self.middle_ind, self.style_count - 1):
            styles.append(self.styles_others[i](fine))

        query = base.unsqueeze(1).permute(1, 0, 2)
        if not self.opts.no_w_attention:
            styles = [
                attention(query, style.unsqueeze(1).permute(1, 0, 2)).permute(1, 0, 2)
                for attention, style in zip(self.cross_attention, styles, strict=True)
            ]
        feature = self._spatial_feature(fine, base, query, no_res) if self.for_feature else None
        return torch.stack(styles, dim=1), base, feature
