"""Read legacy CLCAE state dicts on the CPU. Never import pickled model classes."""

import logging
from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn

logger = logging.getLogger(__name__)


def read_weights(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {path}")
    result = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(result, Mapping):
        raise TypeError(f"Expected a checkpoint dictionary in {path}")
    return result


def state_dict(ckpt: Mapping) -> dict[str, Tensor]:
    weights = ckpt.get("state_dict", ckpt)
    if not weights or not isinstance(weights, Mapping):
        raise ValueError("Empty or invalid state_dict")
    if all(key.startswith("module.") for key in weights):
        weights = {k.removeprefix("module."): v for k, v in weights.items()}
    return weights


def initialize_backbone(encoder: nn.Module, checkpoint: dict, mode: str) -> int:
    """Keep the old raw-key lookup separate from opt-in stage-1 unpacking."""
    if mode not in {"legacy", "shared"}:
        raise ValueError(f"Unknown encoder initialization: {mode}")
    source = checkpoint
    if mode == "shared":
        source = state_dict(checkpoint)
        if any(k.startswith("encoder.") for k in source):
            source = {k[8:]: v for k, v in source.items() if k.startswith("encoder.")}
    keys = encoder.state_dict().keys() & source.keys()
    if mode == "shared":
        required = {
            k
            for k in encoder.state_dict()
            if k.startswith(("body.", "input_layer.", "styles.", "latlayer1.", "latlayer2."))
            and not k.endswith("num_batches_tracked")
        }
        if not keys or (required - keys):
            raise ValueError(f"Incomplete stage-1 backbone ({len(required - keys)} keys missing)")
    encoder.load_state_dict({k: source[k] for k in keys}, strict=False)
    if not keys:
        logger.warning(
            "Legacy initialization matched 0 encoder keys. This reproduces the old "
            "loader for a nested stage-1 checkpoint. Set encoder_init=shared to "
            "explicitly change initialization and load the shared encoder."
        )
    else:
        logger.info("Initialized %d encoder entries (%s)", len(keys), mode)
    return len(keys)
