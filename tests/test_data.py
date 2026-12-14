"""Small local fixtures for both CLCAE training layouts. No pretrained weights."""

import numpy as np
import pytest
import torch
from PIL import Image

from clcae.config import load_config
from clcae.data import InversionDataset, build_datasets, image_transform


def pattern(path):
    # Square with asymmetric content and padded top/bottom like synthetic cars.
    image = Image.new("RGB", (512, 512))
    image.paste((255, 0, 0), (0, 64, 256, 448))
    image.paste((0, 255, 255), (256, 64, 512, 448))
    image.save(path)
    return image


@pytest.mark.parametrize("domain", ["ffhq", "car"])
def test_contrastive_pairs(domain, tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    avg = tmp_path / "mean.png"
    pattern(avg)
    for index in [2, 1]:
        pattern(folder / f"{index}.png")
        np.save(tmp_path / f"{index}.npy", np.full(512, index, dtype=np.float32))
    np.save(tmp_path / "avg.npy", np.zeros(512, dtype=np.float32))
    config = load_config(
        domain,
        "contrastive",
        {
            "train_image_root": folder,
            "test_image_root": folder,
            "train_latent_root": tmp_path,
            "test_latent_root": tmp_path,
            "avg_image_root": avg,
            "avg_latent_root": tmp_path / "avg.npy",
        },
    )
    for split in build_datasets(config):
        image, w, mean, w_avg = split[0]
        assert image.shape == mean.shape == (3, 256, 256)
        assert w.shape == w_avg.shape == (1, 512)
        assert torch.equal(image, mean)
        assert (w == 1).all() and (w_avg == 0).all()


def test_inversion_manifest_crops_only_generated_images(tmp_path):
    synthetic = tmp_path / "car_inversion.png"
    real = tmp_path / "photo.png"
    image = pattern(synthetic)
    pattern(real)
    manifest = tmp_path / "list.txt"
    manifest.write_text(f"{real.name}\n{synthetic.name}\n{real.name}\n")
    config = load_config(
        "car",
        "inversion",
        {
            "train_image_root": manifest,
            "test_image_root": manifest,
            "avg_image_root": real,
        },
    )
    _, dataset = build_datasets(config)
    assert len(dataset) == 3
    x, avg, target = dataset[0]
    assert x.shape == avg.shape == (3, 192, 256)
    assert torch.equal(x, target)
    assert torch.equal(x, image_transform("car")(image.crop((0, 64, 512, 448))))
    assert torch.equal(avg, dataset[1][0])
    assert (avg[:, 0] == -1).all()
    assert not torch.equal(avg, x)


def test_inversion_flips_are_independent_and_ordered(tmp_path):
    photo = tmp_path / "face.png"
    image = pattern(photo)
    dataset = InversionDataset(tmp_path, photo, "ffhq", training=True)
    expected = image_transform("ffhq")(image)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)  # The first draw is below 0.5 and the second is above.
        x, avg, target = dataset[0]
    assert torch.equal(x, expected.flip(-1))
    assert torch.equal(target, x)
    assert torch.equal(avg, expected)
