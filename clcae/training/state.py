"""Portable training state and separate legacy-compatible model exports."""

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass
class Progress:
    """All counters refer to the next update. Validation drives the epoch scheduler."""

    epoch: int = 0
    batch: int = 0
    step: int = 0
    best: float | None = None
    validation_sum: float = 0.0
    validations: int = 0

    def record(self, loss: float) -> bool:
        self.validation_sum += loss
        self.validations += 1
        if self.best is None or loss < self.best:
            self.best = loss
            return True
        return False

    def finish_epoch(self, schedulers):
        # The original AvgMeter returned 0 in epochs without a validation.
        for scheduler in schedulers:
            scheduler.step(self.validation_sum / max(1, self.validations))
        self.epoch += 1
        self.batch = self.validations = 0
        self.validation_sum = 0.0


def unwrap(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def capture_rng(device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(rng, device):
    random.setstate(rng["python"])
    name, keys, pos, gaussian, cached = rng["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def epoch_iterator(loader, progress, device, rng=None):
    """Restore the loader's permutation and worker seeds, then the model's RNG."""
    if hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(progress.epoch)
    if rng is not None:
        restore_rng(rng["epoch"] if progress.batch else rng["next"], device)
    epoch_state = capture_rng(device)
    batches = iter(loader)
    for _ in range(progress.batch):
        next(batches)
    if rng is not None and progress.batch:
        restore_rng(rng["next"], device)
    return epoch_state, batches


def save_atomic(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def options_dict(opts):
    # Keep exported files loadable with torch.load(weights_only=True).
    return {k: str(v) if isinstance(v, (Path, torch.device)) else v for k, v in vars(opts).items()}


def save_best(directory, models, opts, scale):
    for key, model in models.items():
        payload = {"state_dict": unwrap(model).state_dict(), "opts": options_dict(opts)}
        if key == "inversion":
            payload["iter"] = scale
            filename = "best_model.pt"
        else:
            filename = f"best_model_{key}.pt"
        save_atomic(payload, directory / filename)


def save_restart(directory, models, optimizers, schedulers, progress, opts, epoch_rng, batches):
    """Called on every rank. Save one full rolling restart point on rank zero."""
    local = {"epoch": epoch_rng, "next": capture_rng(opts.device)}
    states = [local]
    if dist.is_initialized():
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, local)
        if dist.get_rank() != 0:
            return
    payload = {
        "version": 1,
        "opts": options_dict(opts),
        "models": {k: unwrap(m).state_dict() for k, m in models.items()},
        "optimizers": {k: o.state_dict() for k, o in optimizers.items()},
        "schedulers": {k: s.state_dict() for k, s in schedulers.items()},
        "progress": asdict(progress),
        "rng": states,
        "batches": batches,
    }
    if "inversion" in models:
        payload["latent_avg"] = unwrap(models["inversion"]).latent_avg
    save_atomic(payload, directory / "last.pt")


def load_restart(path, opts, world_size, batches):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state.get("version") != 1 or "progress" not in state:
        raise ValueError(
            "--resume requires last.pt. Use a model checkpoint for initialization only."
        )
    if len(state["rng"]) != world_size or state["batches"] != batches:
        raise ValueError("Resume requires the original world size and batches per epoch")
    for key in (
        "dataset_type",
        "batch_size",
        "test_batch_size",
        "workers",
        "test_workers",
        "val_interval",
        "optim_name",
        "use_ddp",
    ):
        if state["opts"][key] != getattr(opts, key):
            raise ValueError(f"Resume configuration mismatch for {key}")
    return state
