"""Exercise the training contract without updating parameters or downloading weights."""

import json
import random
from argparse import Namespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from clcae.config import load_config
from clcae.training.engine import (
    Stage,
    ValidationShard,
    feature_scale,
    update_limit,
    validate,
)
from clcae.training.ranger import Ranger
from clcae.training.state import (
    Progress,
    capture_rng,
    epoch_iterator,
    load_restart,
    restore_rng,
    save_best,
    save_restart,
)
from scripts.train import main

CPU = torch.device("cpu")


def test_config_only(tmp_path, capsys):
    main(
        [
            "--stage",
            "inversion",
            "--domain",
            "car",
            "--set",
            "workers=0",
            "--set",
            "learning_rate=3e-5",
            "--exp-dir",
            str(tmp_path),
            "--print-config",
        ]
    )
    config = json.loads(capsys.readouterr().out)
    assert config["learning_rate"] == 3e-5
    assert config["moco_lambda"] == 0.1
    assert config["workers"] == 0
    assert not list(tmp_path.iterdir())


def test_legacy_iteration_edges():
    assert [feature_scale(i, 5) for i in range(5)] == [0, 0.25, 0.5, 0.75, 1]
    assert feature_scale(0, 1) == 1
    # The original checks step equality after the update, plus < max at epoch start.
    assert update_limit(20, 5) == 20
    assert update_limit(21, 5) == 22
    assert list(ValidationShard(9, 2, 0, 2)) == [0, 1, 2, 3, 4, 5]
    assert list(ValidationShard(9, 2, 1, 2)) == [6, 7, 8, 8, 8, 8]


def test_running_mean_and_best():
    metrics = []
    state = Progress()
    assert state.record(0.75)
    assert not state.record(0.75)
    assert state.record(0.0)
    state.finish_epoch([Namespace(step=metrics.append)])
    assert metrics == [0.5]
    assert state.epoch == 1
    assert state.validations == 0 and state.best == 0.0


def test_restore_mid_epoch_preserves_shuffle_and_noise():
    previous = capture_rng(CPU)
    try:
        loader = DataLoader(TensorDataset(torch.arange(30)), shuffle=True, batch_size=3)
        state = Progress()
        start, batches = epoch_iterator(loader, state, CPU)
        next(batches)
        state.batch = 1
        torch.rand(17)
        resume = {"epoch": start, "next": capture_rng(CPU)}
        expected = next(batches)[0], torch.rand(10), random.random(), np.random.random()
        _, replay = epoch_iterator(loader, state, CPU, resume)
        actual = next(replay)[0], torch.rand(10), random.random(), np.random.random()
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
    finally:
        restore_rng(previous, CPU)


class _Inversion(nn.Module):
    """Small model with the exact forward and checkpoint boundaries used by AFPSP."""

    def __init__(self, _opts):
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.decoder = nn.Linear(2, 2)
        self.register_buffer("latent_avg", None, persistent=False)
        self.scales = []

    def set_mean(self, value):
        self.latent_avg = value

    def init_weights(self):
        pass

    def load_weights(self):
        self.set_mean(torch.ones(1, 512))

    def forward(self, x, avg, *, return_features, interation, randomize_noise):
        assert return_features and randomize_noise
        assert not self.training and not torch.is_grad_enabled()
        self.scales.append(interation)
        return x + 1, None, None, x, avg, x + 2, x + 3


def _inversion_options():
    opts = load_config(
        "ffhq",
        "inversion",
        {
            "lpips_lambda": 0,
            "contrastive_lambda": 0,
            "feature_matching_lambda": 0,
            "id_lambda": 0,
            "workers": 0,
        },
    )
    opts.device = CPU
    return opts


def test_validation_noise_scale_and_three_outputs(monkeypatch):
    monkeypatch.setattr("clcae.models.AFPSP", _Inversion)
    stage = Stage(_inversion_options(), "inversion", 0, 1, None)
    model = stage.models["inversion"]
    assert not any(p.requires_grad for p in model.decoder.parameters())
    opt = stage.optimizers["inversion"]
    assert isinstance(opt, Ranger)
    assert {id(p) for p in opt.param_groups[0]["params"]} == {
        id(p) for p in model.encoder.parameters()
    }
    x = torch.zeros(12, 3, 2, 2)
    loader = DataLoader(TensorDataset(x, x, x), batch_size=2)
    assert validate(stage, loader, 0.0, 0, CPU) is None
    assert model.scales == [0.0] * 5
    metrics = validate(stage, loader, 0.25, 19, CPU)
    assert metrics["loss"] == 1 + 4 + 9
    assert model.scales[5:] == [0.25] * 6
    assert model.training and not stage.objective.training


def test_full_restart_and_inference_export(tmp_path, monkeypatch):
    monkeypatch.setattr("clcae.models.AFPSP", _Inversion)
    opts = _inversion_options()
    stage = Stage(opts, "inversion", 0, 1, None)
    model = stage.models["inversion"]
    progress = Progress(epoch=1, batch=2, step=6, best=0.30)
    stage.schedulers["inversion"].best = 0.30
    save_restart(
        tmp_path,
        stage.models,
        stage.optimizers,
        stage.schedulers,
        progress,
        opts,
        capture_rng(CPU),
        4,
    )
    state = load_restart(tmp_path / "last.pt", opts, 1, 4)
    assert Progress(**state["progress"]) == progress
    restored = Stage(opts, "inversion", 0, 1, state)
    assert restored.schedulers["inversion"].best == 0.30
    net = restored.models["inversion"]
    torch.testing.assert_close(net.latent_avg, model.latent_avg)
    torch.testing.assert_close(net.state_dict(), model.state_dict())
    save_best(tmp_path, stage.models, opts, 0.75)
    best = torch.load(tmp_path / "best_model.pt", weights_only=True)
    assert set(best) == {"state_dict", "opts", "iter"}
    assert best["iter"] == 0.75 and "latent_avg" not in best["state_dict"]
    with pytest.raises(ValueError, match="last.pt"):
        load_restart(tmp_path / "best_model.pt", opts, 1, 4)
    with pytest.raises(ValueError, match="world size"):
        load_restart(tmp_path / "last.pt", opts, 2, 4)


def test_contrastive_exports_are_separate(tmp_path):
    opts = load_config("car", "contrastive")
    models = {"image": nn.Linear(3, 4), "latent": nn.Linear(4, 4)}
    save_best(tmp_path, models, opts, None)
    for key, module in models.items():
        ckpt = torch.load(tmp_path / f"best_model_{key}.pt", weights_only=True)
        assert set(ckpt) == {"state_dict", "opts"}
        torch.testing.assert_close(ckpt["state_dict"], module.state_dict())


@torch.no_grad()
def test_contrastive_objective_and_optimizer_boundaries(monkeypatch):
    class Tower(nn.Module):
        def __init__(self, opts):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(()))

        def init_weights(self):
            pass

        def load_weights(self):
            pass

        def forward(self, x, avg):
            return x - avg

    class ImageTower(Tower):
        def forward(self, x, avg):
            return super().forward(x, avg), self.scale.exp()

    monkeypatch.setattr("clcae.models.ImageEncoder", ImageTower)
    monkeypatch.setattr("clcae.models.LatentEncoder", Tower)
    opts = load_config("car", "contrastive")
    opts.device = CPU
    stage = Stage(opts, "contrastive", 0, 1, None)
    eye, zeros = torch.eye(2), torch.zeros(2, 2)
    loss, metrics, images = stage.forward((eye, eye, zeros, zeros), None)
    expected = nn.functional.cross_entropy(eye * torch.ones(()).exp(), torch.arange(2))
    torch.testing.assert_close(loss, expected)
    assert metrics["loss"] == metrics["loss_contrastive"] and images is None
    assert set(stage.optimizers) == {"image", "latent"}
    for key, model in stage.models.items():
        assert stage.optimizers[key].param_groups[0]["params"][0] is model.scale
        assert stage.schedulers[key].optimizer is stage.optimizers[key]
