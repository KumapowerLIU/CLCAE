"""Architecture and branch checks without a GPU, downloaded weights or training."""

import pytest
import torch
from torch.nn import functional as F

from clcae.config import load_config
from clcae.models import AFPSP, ImageEncoder, LatentEncoder
from clcae.models.stylegan2.model import Generator, NoiseInjection
from clcae.models.stylegan2.op import fused_leaky_relu, upfirdn2d


@pytest.mark.parametrize(
    "domain,height,styles,encoder_keys,decoder_keys",
    [("ffhq", 256, 18, 891, 171), ("car", 192, 16, 835, 153)],
)
def test_released_shapes(domain, height, styles, encoder_keys, decoder_keys):
    opts = load_config(domain)
    with torch.device("meta"), torch.no_grad():
        model = AFPSP(opts).eval()
        model.latent_avg = torch.zeros(1, 512)
        assert len(model.encoder.state_dict()) == encoder_keys
        assert len(model.decoder.state_dict()) == decoder_keys
        assert "latent_avg" not in model.state_dict()
        x = torch.empty(2, 3, height, 256)
        result = model(x, x, return_features=True, randomize_noise=False, interation=1.0)
        assert result.w.shape == result.w_plus.shape == (2, styles, 512)
        assert result.feature.shape == result.target_feature.shape == (2, 512, 16, 16)
        assert result.image.shape == result.w_image.shape == result.w_plus_image.shape == x.shape


def test_stage_one_image_and_latent_shapes():
    opts = load_config("ffhq", "contrastive")
    with torch.device("meta"), torch.no_grad():
        image = ImageEncoder(opts).eval()
        latent = LatentEncoder(opts).eval()
        x = torch.empty(2, 3, 256, 256)
        w = torch.empty(2, 1, 512)
        embedding, scale = image(x, x)
        assert scale.ndim == 0
        assert embedding.shape == latent(w, w).shape == (2, 512)
        assert len(image.encoder.state_dict()) == 399


def test_feature_prefix_and_injection_order():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(76)
        generator = Generator(size=16, style_dim=8, n_mlp=1).eval()
        # Nonzero noise coefficients exercise the per-layer fixed-noise lookup.
        for module in generator.modules():
            if isinstance(module, NoiseInjection):
                module.weight.fill_(0.1)
        w = torch.randn(1, generator.n_latent, 8)
        options = {"input_is_latent": True, "randomize_noise": False, "return_features": True}
        original, features = generator([w], **options)
        assert torch.equal(features[5], generator.feature_at(w, 5))
        with pytest.raises(ValueError):
            generator.feature_at(w, 6)

        # The target at the injection depth is saved before blending, not after.
        injected = [None] * (generator.num_layers + 1)
        injected[3] = torch.zeros_like(features[3])
        changed, new_features = generator([w], features_in=injected, **options)
        assert torch.equal(features[3], new_features[3])
        assert not torch.equal(features[4], new_features[4])
        assert not torch.equal(original, changed)
        unchanged, _ = generator([w], features_in=injected, feature_scale=0, **options)
        assert torch.equal(original, unchanged)


def test_cpu_stylegan_operators():
    x = torch.arange(2 * 3 * 4 * 5, dtype=torch.float64).reshape(2, 3, 4, 5) - 42
    bias = torch.tensor([0.5, -0.5, 2.0])
    expected = F.leaky_relu(x + bias[None, :, None, None], 0.2) * (2**0.5)
    torch.testing.assert_close(fused_leaky_relu(x, bias), expected, rtol=0, atol=0)

    # Use a non-symmetric filter so a missed kernel flip cannot go unnoticed.
    kernel = x.new_tensor([[1, 2], [3, 4]])
    upsampled = x.new_zeros(2, 3, 8, 10)
    upsampled[:, :, ::2, ::2] = x
    expected = F.conv2d(
        F.pad(upsampled, (1, 0, 1, 0)),
        kernel.flip((0, 1))[None, None].repeat(3, 1, 1, 1),
        stride=2,
        groups=3,
    )
    actual = upfirdn2d(x, kernel, up=2, down=2, pad=(1, 0))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_frozen_decoder_keeps_feature_and_latent_derivatives():
    # This is a derivative check on small synthetic inputs. No model update is made.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        generator = Generator(size=8, style_dim=8, n_mlp=1).requires_grad_(False).eval()
        w = torch.randn(1, generator.n_latent, 8, requires_grad=True)
        feature = torch.randn(1, 512, 4, 4, requires_grad=True)
        for scale in (0.0, 0.5, 1.0):
            rgb, _ = generator(
                [w],
                input_is_latent=True,
                randomize_noise=False,
                features_in=[None, feature, None, None],
                feature_scale=scale,
            )
            dw, df = torch.autograd.grad(rgb.square().mean(), (w, feature))
            assert torch.isfinite(dw).all() and torch.isfinite(df).all()
            assert dw.abs().max() > 0
            assert bool(df.abs().max() > 0) == (scale > 0)
