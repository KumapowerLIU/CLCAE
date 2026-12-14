"""Regression tests use synthetic tensors and substitutes for external weights."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from clcae.config import load_config
from clcae.losses import ClipLoss, InversionLoss, inversion
from clcae.losses.contrastive import ContrastiveID


def test_stage_one_negative_pool(monkeypatch):
    """Only local embeddings receive gradients through the all-gather."""
    image = torch.tensor([[0.8, 0.6]], requires_grad=True)
    latent = torch.tensor([[0.5, 0.4]], requires_grad=True)
    remote = torch.tensor([[-0.4, -0.4]])
    scale = torch.tensor(2.0)
    loss = ClipLoss(cache_labels=True, rank=1, world_size=2)

    def gather(parts, value):
        assert not value.requires_grad
        parts[0].copy_(remote)
        parts[1].copy_(value)

    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    actual = loss(image, latent, scale)
    logits = scale * torch.cat((remote, image)) @ torch.cat((remote, latent)).T
    labels = torch.arange(2)
    expected = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(actual, (image, latent))
    assert all(t.abs().sum() > 0 for t in grads)
    torch.testing.assert_close(
        grads, torch.autograd.grad(expected, (image, latent)), rtol=0, atol=0
    )
    assert ClipLoss()(image, latent, scale).item() == 0


class PerceptualStub(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.calls = 0

    def encode(self, x):
        return x

    def forward(self, prediction, target):
        self.calls += 1
        return F.l1_loss(prediction, target)


class SimilarityStub(inversion.Similarity):
    def __init__(self, **kwargs):
        nn.Module.__init__(self)

    @staticmethod
    def encode(image):
        return F.normalize(image.mean((2, 3)), dim=1)


class AlignmentStub(ContrastiveID):
    def __init__(self, opts):
        nn.Module.__init__(self)
        self.loss = ClipLoss()

    @staticmethod
    def image(image, average):
        return (image - average).mean((2, 3)), 2.5

    @staticmethod
    def latent(w, average):
        return (w - average)[:, 0, :3]


@pytest.fixture(params=["ffhq", "car"])
def batch(request, monkeypatch):
    monkeypatch.setattr(inversion, "LPIPS", PerceptualStub)
    monkeypatch.setattr(inversion, "Similarity", SimilarityStub)
    monkeypatch.setattr(inversion, "ContrastiveID", AlignmentStub)
    cfg = load_config(request.param)
    criterion = InversionLoss(cfg)
    rng = torch.Generator().manual_seed(21)

    def tensor(*shape, grad=False):
        return torch.randn(*shape, generator=rng, requires_grad=grad)

    x, avg = tensor(4, 3, 12, 16), tensor(4, 3, 12, 16)
    rec, ww, w = [tensor(*x.shape, grad=True) for _ in range(3)]
    latent, base = [tensor(4, cfg.n_styles, 512, grad=True) for _ in range(2)]
    feature, target = tensor(4, 4, 8, 8, grad=True), tensor(4, 4, 8, 8)
    values = (x, x, rec, avg, latent, base, feature, target, ww, w, tensor(1, 512))
    return SimpleNamespace(
        cfg=cfg, loss=criterion, values=values, grads=(rec, ww, w, base, feature)
    )


def test_inversion_terms(batch):
    cfg, values = batch.cfg, batch.values
    total, metrics = batch.loss(*values)
    x, _, rec, avg, _, base, feat, ref, ww, w, latent_avg = values
    assert batch.loss.lpips.calls == 3
    assert metrics["loss_contras"] == batch.loss.alignment(w, avg, base[:, :1], latent_avg).item()
    assert metrics["loss_feature"] == F.mse_loss(feat, ref).item()
    expected = metrics["loss_contras"] + 0.01 * metrics["loss_feature"]
    name = "loss_moco" if cfg.domain == "car" else "loss_id"
    for suffix, pred in zip(("", "_ww", "_w"), (rec, ww, w), strict=True):
        assert metrics["loss_lpips" + suffix] == F.l1_loss(pred, x).item()
        expected += (
            0.1 * metrics[name + suffix]
            + F.mse_loss(pred, x).item()
            + 0.2 * metrics["loss_lpips" + suffix]
        )
    assert expected == pytest.approx(total.item())
    gradients = torch.autograd.grad(total, batch.grads)
    assert all(grad.abs().sum() > 0 for grad in gradients)
    assert not gradients[3][:, 1:].any()  # Only the foundation code enters alignment.


def test_inversion_lpips_off(batch):
    batch.cfg.multi_scale_lpips = False
    _, metrics = batch.loss(*batch.values)
    assert batch.loss.lpips.calls == 0
    assert all(metrics["loss_lpips" + suffix] == 0 for suffix in ("", "_ww", "_w"))


@pytest.mark.filterwarnings("ignore:Converting a tensor with requires_grad=True:UserWarning")
def test_against_reference_loss(batch):
    """Run with CLCAE_REFERENCE pointing to a trusted, unmodified CLCAE checkout."""
    import ast
    import hashlib
    import os
    from functools import partial
    from pathlib import Path

    if not (reference := os.environ.get("CLCAE_REFERENCE")):
        pytest.skip("Set CLCAE_REFERENCE to run the original source comparison")

    checksums = {
        "training/inversion_coach.py": "587956cf95f81d3659cd029de7f7cc210335704e7ba0706e955ff7f1be277edf",
        "criteria/contrastive_loss.py": "f45413af0aee791aec722806e6fed3f1b8ad8a7b9cf371f44ff4cf0385cfbffe",
        "criteria/contrastive_id_loss.py": "3a45d61388b223c1ace70c22607e7560a7823a606f4aba0714cdacb284209b63",
        "criteria/id_loss.py": "8b997c3c80a12d89aa40d9e02971b1a9b85429e141c4ca4aef8f4380374e49eb",
        "criteria/moco_loss.py": "5a39a1cd52e80159632b869db9db7160b91739d342a875ba683634620a9bb73a",
    }

    def legacy(path, name, **dependencies):
        # Extract only the old function or class to avoid its eager CUDA imports.
        file = Path(reference) / path
        source = file.read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != checksums[path]:
            pytest.fail(f"Expected the original 55986ea source at {file}")
        tree = ast.parse(source)
        node = next(n for n in ast.walk(tree) if getattr(n, "name", None) == name)
        scope = {"torch": torch, "nn": nn, "F": F, **dependencies}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(file), "exec"), scope)  # noqa: S102
        return scope[name]

    coach = "training/inversion_coach.py"
    original = legacy(coach, "calc_loss", downscale=legacy(coach, "downscale"))
    old_clip = legacy("criteria/contrastive_loss.py", "ClipLoss")()
    old_alignment = legacy("criteria/contrastive_id_loss.py", "forward")
    old_similarity = legacy(
        "criteria/id_loss.py" if batch.cfg.domain == "ffhq" else "criteria/moco_loss.py", "forward"
    )
    similarity = partial(old_similarity, SimpleNamespace(extract_feats=SimilarityStub.encode))
    teacher = SimpleNamespace(
        net_image=SimpleNamespace(forward=AlignmentStub.image),
        net_latent=SimpleNamespace(forward=AlignmentStub.latent),
        contrastive_loss=old_clip,
    )
    legacy_lpips = PerceptualStub()
    state = SimpleNamespace(
        opts=batch.cfg,
        lpips_loss=legacy_lpips,
        scale_mode="bilinear",
        id_loss=similarity,
        moco_loss=similarity,
        mse_loss=nn.MSELoss(),
        contrastive_id_loss=partial(old_alignment, teacher),
        net=SimpleNamespace(module=SimpleNamespace(latent_avg=batch.values[-1])),
    )
    ref, ref_metrics, _ = original(state, *batch.values[:-1])
    actual, metrics = batch.loss(*batch.values)
    assert legacy_lpips.calls == 12 and batch.loss.lpips.calls == 3
    assert metrics == pytest.approx(ref_metrics, abs=2e-7)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual, batch.grads),
        torch.autograd.grad(ref, batch.grads),
        rtol=0,
        atol=0,
    )
