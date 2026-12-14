"""ArcFace backbone adapted from TreB1eN/InsightFace_Pytorch."""

from torch import Tensor, nn

from .helpers import ir_body, ir_stem, l2_norm


class Backbone(nn.Module):
    def __init__(
        self,
        input_size: int,
        num_layers: int,
        mode: str = "ir",
        drop_ratio: float = 0.4,
        affine: bool = True,
    ):
        super().__init__()
        if input_size not in (112, 224):
            raise ValueError("ArcFace expects 112 or 224 pixel inputs")
        side = input_size // 16
        self.input_layer = ir_stem()
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(drop_ratio),
            nn.Flatten(),
            nn.Linear(512 * side * side, 512),
            nn.BatchNorm1d(512, affine=affine),
        )
        self.body = ir_body(num_layers, mode)

    def forward(self, x: Tensor) -> Tensor:
        return l2_norm(self.output_layer(self.body(self.input_layer(x))))
