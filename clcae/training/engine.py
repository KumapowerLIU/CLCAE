"""Shared training loop for the two CLCAE stages, including their distinct objectives."""

import json
import os
import random
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, DistributedSampler, Sampler

from .ranger import Ranger
from .state import (
    Progress,
    epoch_iterator,
    load_restart,
    options_dict,
    save_best,
    save_restart,
    unwrap,
)


class ValidationShard(Sampler[int]):
    """Contiguous per-rank validation indices, repeating the final sample for padding."""

    def __init__(self, size, batch_size, rank, world_size):
        self.size = size
        unit = batch_size * world_size
        self.length = ((size + unit - 1) // unit) * batch_size
        self.start = rank * self.length

    def __iter__(self):
        return (min(i, self.size - 1) for i in range(self.start, self.start + self.length))

    def __len__(self):
        return self.length


def loaders(opts, rank, world_size):
    from clcae.data import build_datasets

    train, valid = build_datasets(opts)
    # Historical validation padded to the training batch and then dropped partial test batches.
    sampler = DistributedSampler(train) if opts.use_ddp else None
    shard = ValidationShard(len(valid), opts.batch_size, rank, world_size) if opts.use_ddp else None
    training = DataLoader(
        train,
        batch_size=opts.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=opts.workers,
        drop_last=True,
    )
    validation = DataLoader(
        valid,
        batch_size=opts.test_batch_size,
        sampler=shard,
        num_workers=opts.test_workers,
        drop_last=True,
    )
    if not len(training) or not len(validation):
        raise ValueError("Both splits must provide at least one full batch on each rank")
    return training, validation


def feature_scale(batch, batches):
    # Reset every epoch. A one-batch dataset has only the endpoint.
    return batch / (batches - 1) if batches > 1 else 1.0


def update_limit(max_steps, batches):
    """Match the legacy zero-based stop check inside the loop and epoch guard outside."""
    return max_steps + int(max_steps % batches != 0)


def average_validation(rows, examples, device):
    """Aggregate equally weighted batch means, retaining the original DDP padding rules."""
    keys = sorted(rows[0])
    if not dist.is_initialized():
        return {k: sum(row[k] for row in rows) / len(rows) for k in keys}
    local = torch.tensor([[row[k] for k in keys] for row in rows], device=device)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    # Legacy distributed_concat sliced its vector of batch losses by *dataset* length.
    values = torch.cat(gathered)[:examples]
    return dict(zip(keys, (sum(values) / len(values)).tolist()))


class Stage:
    """Define the two objectives explicitly. Only the inversion encoder is optimized in stage 2."""

    def __init__(self, opts, stage, rank, world_size, restart):
        from clcae.losses import ClipLoss, InversionLoss
        from clcae.models import AFPSP, ImageEncoder, LatentEncoder

        self.inversion = stage == "inversion"
        if self.inversion:
            models = {"inversion": AFPSP(opts)}
        else:
            models = {"image": ImageEncoder(opts), "latent": LatentEncoder(opts)}

        if restart is None:
            for model in models.values():
                model.init_weights()
            for model in models.values():
                model.load_weights()
        else:
            for key, model in models.items():
                model.load_state_dict(restart["models"][key], strict=True)
            if self.inversion:
                models["inversion"].set_mean(restart["latent_avg"])

        if self.inversion:
            if models["inversion"].latent_avg is None:
                raise ValueError("Inversion requires the StyleGAN latent average")
            # Keep the path from losses through the generator to the encoder differentiable.
            models["inversion"].decoder.requires_grad_(False)
            self.objective = InversionLoss(opts).to(opts.device).eval()
        else:
            self.objective = ClipLoss(
                cache_labels=opts.use_ddp,
                rank=rank,
                world_size=world_size,
            ).to(opts.device)

        self.models = {}
        self.optimizers = {}
        self.schedulers = {}
        optimizer = {"ranger": Ranger, "adam": torch.optim.Adam}[opts.optim_name]
        for key, model in models.items():
            if opts.use_ddp and opts.device.type == "cuda":
                model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model.to(opts.device)
            if opts.use_ddp:
                ids = [opts.device.index] if opts.device.type == "cuda" else None
                model = DDP(model, device_ids=ids, find_unused_parameters=True)
            self.models[key] = model
            target = unwrap(model).encoder if self.inversion else model
            params = [p for p in target.parameters() if p.requires_grad]
            opt = self.optimizers[key] = optimizer(params, lr=opts.learning_rate)
            scheduler = self.schedulers[key] = ReduceLROnPlateau(opt, patience=10, factor=0.1)
            if restart is not None:
                opt.load_state_dict(restart["optimizers"][key])
                scheduler.load_state_dict(restart["schedulers"][key])

    def forward(self, batch, scale):
        if not self.inversion:
            image, latent, avg_image, avg_latent = batch
            x, temperature = self.models["image"](image, avg_image)
            y = self.models["latent"](latent, avg_latent)
            loss = self.objective(x, y, temperature)
            value = loss.detach().item()
            return loss, {"loss": value, "loss_contrastive": value}, None

        model = self.models["inversion"]
        x, average, y = batch
        # Both train and validation use randomized generator noise. The edit path is separate.
        rgb, wp, w, feature, target, image_wp, image_w = model(
            x, average, return_features=True, interation=scale, randomize_noise=True
        )
        loss, metrics = self.objective(
            x, y, rgb, average, wp, w, feature, target, image_wp, image_w, unwrap(model).latent_avg
        )
        return loss, metrics, (x, image_w, image_wp, rgb)


def _batch(batch, device):
    return tuple(t.to(device=device, dtype=torch.float32) for t in batch)


@torch.no_grad()
def _preview(directory, step, images):
    rows = [torch.cat([image[i] for image in images], dim=2) for i in range(min(2, len(images[0])))]
    pixels = (torch.cat(rows, dim=1).clamp(-1, 1) + 1) * 127.5
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.byte().permute(1, 2, 0).cpu().numpy()).save(directory / f"{step:08}.png")


@torch.no_grad()
def validate(stage, loader, scale, step, device):
    for model in stage.models.values():
        model.eval()
    try:
        rows = []
        for batch in loader:
            _, metrics, _ = stage.forward(_batch(batch, device), scale)
            rows.append(metrics)
            if step == 0 and len(rows) == 5:
                return None  # Initial five-batch sanity check is excluded from best selection.
        return average_validation(rows, len(loader.dataset), device)
    finally:
        for model in stage.models.values():
            model.train()


def _log(directory, split, step, scale, metrics):
    data = dict(split=split, step=step, feature_scale=scale, **metrics)
    line = json.dumps(data)
    print(line, flush=True)
    with (directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        print(line, file=stream)


def _run(opts, stage_name, rank, world_size, resume):
    directory = Path(opts.exp_dir)
    checkpoints = directory / "checkpoints"
    training, validation = loaders(opts, rank, world_size)
    batches = len(training)
    restart = load_restart(resume, opts, world_size, batches) if resume else None
    stage = Stage(opts, stage_name, rank, world_size, restart)
    if rank == 0:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "options.json").write_text(json.dumps(options_dict(opts), indent=2) + "\n")
    progress = Progress(step=opts.global_step or 0)
    rng = None
    if restart is not None:
        progress = Progress(**restart["progress"])
        rng = restart["rng"][rank]
        del restart

    limit = update_limit(opts.max_steps, batches)
    interval = opts.save_interval or opts.max_steps
    while progress.step < limit:
        epoch_rng, iterator = epoch_iterator(training, progress, opts.device, rng)
        rng = None
        for batch in iterator:
            step = progress.step
            scale = feature_scale(progress.batch, batches) if stage.inversion else None
            for opt in stage.optimizers.values():
                opt.zero_grad(set_to_none=True)
            loss, metrics, images = stage.forward(_batch(batch, opts.device), scale)
            loss.backward()
            for opt in stage.optimizers.values():
                opt.step()
            if rank == 0:
                if step % opts.board_interval == 0:
                    _log(directory, "train", step, scale, metrics)
                if images and (step % opts.image_interval == 0 or (step < 1000 and step % 25 == 0)):
                    _preview(directory / "samples", step, images)
            del loss, images

            # The two stages differ at epoch boundaries. Retain validation at both ends of
            # each inversion epoch with the current scale, including the endpoint zero.
            if step % opts.val_interval == 0 or step == opts.max_steps or scale in (0.0, 1.0):
                metrics = validate(stage, validation, scale, step, opts.device)
                if metrics is not None:
                    improved = progress.record(metrics["loss"])
                    if rank == 0:
                        _log(directory, "val", step, scale, metrics)
                        if improved:
                            save_best(checkpoints, stage.models, opts, scale)

            progress.step += 1
            progress.batch += 1
            if progress.batch == batches:
                progress.finish_epoch(stage.schedulers.values())
            done = progress.step >= limit
            if step % interval == 0 or scale == 1.0 or done:
                save_restart(
                    checkpoints,
                    stage.models,
                    stage.optimizers,
                    stage.schedulers,
                    progress,
                    opts,
                    epoch_rng,
                    batches,
                )
            if done:
                return


def train(opts: Namespace, stage: str, *, resume=None, device="cuda"):
    """Launch single-process training or join the process group created by torchrun."""
    if stage not in {"contrastive", "inversion"} or opts.stage != stage:
        raise ValueError("The stage must match the loaded configuration")
    if any(
        v <= 0
        for v in (opts.max_steps, opts.val_interval, opts.board_interval, opts.image_interval)
    ):
        raise ValueError("Step limits and intervals must be positive")
    opts.use_ddp = "LOCAL_RANK" in os.environ
    opts.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    opts.device = torch.device(device)
    if opts.device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for a CPU run.")
        opts.device = torch.device("cuda", opts.local_rank)
        torch.cuda.set_device(opts.device)
    seed = 1 + opts.local_rank if opts.use_ddp else 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if opts.use_ddp:
        dist.init_process_group("nccl" if opts.device.type == "cuda" else "gloo")
    try:
        rank = dist.get_rank() if opts.use_ddp else 0
        world = dist.get_world_size() if opts.use_ddp else 1
        _run(opts, stage, rank, world, resume)
    finally:
        if opts.use_ddp:
            dist.destroy_process_group()
