"""Reproduce the CLCAE input geometry, pairing and flip order."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms as T


def image_transform(domain: str, *, training: bool = False, contrastive: bool = False) -> T.Compose:
    """Resize RGB PIL input and normalize it to [-1, 1]. Stage one always uses a square."""
    if domain not in ("ffhq", "car"):
        raise ValueError(f"Unknown image domain {domain!r}")
    size = (192, 256) if domain == "car" and not contrastive else (256, 256)
    operations = [T.Resize(size)]
    if training and not contrastive:
        operations.append(T.RandomHorizontalFlip(0.5))
    return T.Compose([*operations, T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])


def _files(root: str | Path, *, contrastive: bool = False) -> list[Path]:
    """Retain legacy lexicographic sorting and repeated entries in manifests."""
    root = Path(root).expanduser()
    if root.is_file():
        paths = []
        for line in sorted(root.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                path = Path(line).expanduser()
                # Old lists use paths relative to the working directory.
                if not path.is_absolute() and not path.exists():
                    path = root.parent / path
                paths.append(path)
    elif root.is_dir():
        extensions = {".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".tiff"}
        if not contrastive:
            extensions.add(".webp")
        paths = sorted(
            (p for p in root.rglob("*") if p.suffix.lower() in extensions and p.is_file()), key=str
        )
    else:
        raise FileNotFoundError(root)
    if not paths:
        raise ValueError(f"No images listed under {root}")
    return paths


def _rgb(path: str | Path) -> Image.Image:
    # The original training reader tolerated truncated files. Scope that option
    # to the worker's decode instead of changing PIL behavior on package import.
    previous = ImageFile.LOAD_TRUNCATED_IMAGES
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with Image.open(path) as image:
            return image.convert("RGB")
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = previous


def _latent(path: str | Path) -> Tensor:
    value = np.load(path, allow_pickle=False)
    if value.shape not in ((512,), (1, 512)):
        raise ValueError(f"Expected a single 512-dimensional W in {path}, got {value.shape}")
    return torch.from_numpy(value.reshape(1, 512))


class ContrastiveDataset(Dataset):
    """Pair synthetic images with W codes using the original filename prefix."""

    def __init__(self, images, latents, mean_image, mean_latent, domain: str):
        self.paths = _files(images, contrastive=True)
        self.latents = Path(latents).expanduser()
        self.transform = image_transform(domain, contrastive=True)
        self.mean_image = self.transform(_rgb(mean_image))
        self.mean_latent = _latent(mean_latent)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        name = path.name.split(".", 1)[0]
        latent = _latent(self.latents / f"{name}.npy")
        return self.transform(_rgb(path)), latent, self.mean_image, self.mean_latent


class InversionDataset(Dataset):
    """Read real and generated images. Only marked synthetic cars have black padding."""

    def __init__(
        self,
        images,
        mean_image,
        domain: str,
        *,
        training: bool,
        car_crop_marker: str | None = "car_inversion",
    ):
        self.paths = _files(images)
        self.mean_image = _rgb(mean_image)
        self.transform = image_transform(domain, training=training)
        self.car_crop_marker = car_crop_marker if domain == "car" else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = _rgb(path)
        if self.car_crop_marker and self.car_crop_marker in str(path):
            image = image.crop((0, 64, 512, 448))
        # The original recipe samples the two flips independently, in this order.
        x = self.transform(image)
        average = self.transform(self.mean_image)
        return x, average, x


def build_datasets(opts: Namespace) -> tuple[Dataset, Dataset]:
    """Build both splits from an FFHQ or Car stage configuration."""
    domain, _, stage = opts.dataset_type.partition("_encode_")

    def split(name: str) -> Dataset:
        images = getattr(opts, f"{name}_image_root")
        if stage == "contrastive":
            return ContrastiveDataset(
                images,
                getattr(opts, f"{name}_latent_root"),
                opts.avg_image_root,
                opts.avg_latent_root,
                domain,
            )
        if stage == "inversion":
            return InversionDataset(
                images,
                opts.avg_image_root,
                domain,
                training=name == "train",
                car_crop_marker=getattr(opts, "car_crop_marker", "car_inversion"),
            )
        raise ValueError(f"Unknown dataset {opts.dataset_type!r}")

    return split("train"), split("test")
