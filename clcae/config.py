"""Resolve the two public model configurations without private filesystem paths."""

from argparse import Namespace
from pathlib import Path
from typing import Any

import yaml

PACKAGE = Path(__file__).resolve().parent
DOMAINS = ("ffhq", "car")
STAGES = ("contrastive", "inversion")


def load_config(
    domain: str, stage: str = "inversion", overrides: dict[str, Any] | None = None
) -> Namespace:
    if domain not in DOMAINS or stage not in STAGES:
        raise ValueError(f"Expected one of {DOMAINS} and one of {STAGES}")
    values = {}
    for name in ("shared", domain):
        path = PACKAGE / "configs" / f"{name}.yaml"
        values.update(yaml.safe_load(path.read_text(encoding="utf-8")))
    contrastive = stage == "contrastive"
    root = f"data/{domain}"
    first = f"runs/{domain}/contrastive/checkpoints"
    assets = PACKAGE / "assets" / domain
    values.update(
        domain=domain,
        stage=stage,
        exp_dir=f"runs/{domain}/{stage}",
        dataset_type=f"{domain}_encode_{stage}",
        train_contrastive=contrastive,
        train_inversion=not contrastive,
        stylegan_weights=f"weights/stylegan2-{domain}-config-f.pt",
        contrastive_model_image=f"{first}/best_model_image.pt",
        contrastive_model_latent=f"{first}/best_model_latent.pt",
        avg_image_root=str(assets / "mean.png"),
        avg_latent_root=str(assets / "mean.npy"),
        train_image_root=f"{root}/train/image" if contrastive else f"{root}/train_img.txt",
        test_image_root=f"{root}/test/image" if contrastive else f"{root}/val_img.txt",
        train_latent_root=f"{root}/train/latent",
        test_latent_root=f"{root}/test/latent",
    )
    if contrastive:
        # No stage 1 batch size was recorded. Fall back to the original parser defaults.
        values.update(batch_size=2, test_batch_size=2, learn_in_w=False, output_size=1024)
    if overrides:
        unknown = overrides.keys() - values.keys()
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        values.update(overrides)
    if values["encoder_init"] not in ("legacy", "shared"):
        raise ValueError("encoder_init must be legacy or shared")
    if values["encoder_type"] != "GradualStyleEncoder" or any(
        values[k] for k in ("not_for_ww", "not_for_feature", "train_decoder")
    ):
        raise ValueError("The release uses GradualStyleEncoder, W+, features and a fixed decoder")
    values["n_styles"] = 2 * (values["output_size"].bit_length() - 1) - 2
    return Namespace(**values)
