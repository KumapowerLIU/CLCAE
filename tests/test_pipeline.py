"""Local tests use tiny tensors. Run compare_release.py separately for CUDA parity."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from clcae import CLCAE
from clcae.cli import inputs
from clcae.config import load_config
from clcae.editing import CAR, FACE
from clcae.models.checkpoints import initialize_backbone, state_dict
from clcae.pipeline import to_image


def test_car_direction_moves_only_the_declared_layers_and_keeps_examples_independent():
    wp = torch.randn(2, 16, 512)
    axis = torch.eye(80, 512)[:, None, :]
    pca = {"mean": torch.zeros(1, 512), "comp": axis, "std": torch.ones(80)}
    edit = CAR["color"]
    actual = edit.apply(wp, pca)
    expected = wp.clone()
    expected[:, 9:11, 22] += (-27 - wp[:, 0, 22]).unsqueeze(-1)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[1:], edit.apply(wp[1:], pca))
    torch.testing.assert_close(edit.apply(wp.flip(0), pca).flip(0), actual)


def test_pose_uses_first_vector():
    direction = torch.randn(1, 18, 512)
    torch.testing.assert_close(FACE["pose"].offset(direction, 2), direction[:, 0] * 2)
    assert to_image(torch.tensor([[[[-1.0]], [[0.0]], [[1.0]]]])).getpixel((0, 0)) == (0, 127, 255)


def test_nested_weights_are_only_unpacked_for_the_explicit_initialization(caplog):
    model = nn.Linear(7, 3)
    original = model.weight.detach().clone()
    ck = {
        "state_dict": {
            "encoder.weight": torch.ones_like(model.weight),
            "encoder.bias": torch.zeros_like(model.bias),
        }
    }
    assert initialize_backbone(model, ck, "legacy") == 0
    assert "matched 0" in caplog.text
    torch.testing.assert_close(model.weight, original)
    assert initialize_backbone(model, ck, "shared") == 2
    torch.testing.assert_close(model.weight, torch.ones_like(model.weight))
    assert state_dict({"module.key": 1}) == {"key": 1}
    with pytest.raises(ValueError, match="Incomplete"):
        initialize_backbone(model, {"not_a_backbone": torch.eye(2)}, "shared")


@pytest.mark.parametrize("domain", ["ffhq", "car"])
def test_released_recipe_and_assets(domain):
    opts = load_config(domain)
    assert opts.batch_size == 4 and opts.contrastive_lambda == 1.0
    assert (
        opts.lpips_lambda == 0.2 and opts.l2_lambda == 1.0 and opts.feature_matching_lambda == 0.01
    )
    assert (opts.id_lambda, opts.moco_lambda) == ((0.1, 0) if domain == "ffhq" else (0, 0.1))
    assert opts.n_styles == (18 if domain == "ffhq" else 16)
    assert np.load(opts.avg_latent_root, allow_pickle=False).shape == (512,)
    with Image.open(opts.avg_image_root) as im:
        assert im.size == (opts.output_size,) * 2
    with pytest.raises(FileNotFoundError):
        CLCAE.from_pretrained(domain, checkpoint="not-a-model.pt")
    with pytest.raises(ValueError, match="Unknown settings"):
        load_config(domain, overrides={"constrastive_lambda": 0.1})


def test_directory_discovery_retains_relative_names(tmp_path):
    for rel in ["a/x.png", "b/x.png", "a/x.jpg", "readme.txt"]:
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True)
        path.touch()
    paths = inputs(tmp_path)
    assert len(paths) == 3
    assert len({item[1] for item in paths}) == 3
    assert inputs(tmp_path / "a/x.jpg") == [(tmp_path / "a/x.jpg", Path())]
