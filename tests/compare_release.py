"""Run the public 55986ea and current CLCAE side by side. No optimizer or updates.

Each input is a single RGB file. --fixtures optionally points at the previous
ffhq-edits / car-edits galleries to compare already exported 8-bit PNGs too.
"""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from clcae import CLCAE
from clcae.config import load_config
from clcae.pipeline import to_image


def compare(old, new):
    torch.testing.assert_close(old, new, rtol=0, atol=0)
    return (old - new).abs().max().item()


def png_diff(current, path):
    with Image.open(path) as im:
        saved = np.asarray(im, dtype=np.int16)
    diff = np.abs(saved - np.asarray(to_image(current), dtype=np.int16))
    return {
        "max": int(diff.max()),
        "different": int(np.count_nonzero(diff)),
        "total": int(diff.size),
    }


def checksums(file):
    h = hashlib.sha256()
    with open(file, "rb") as f:
        while data := f.read(4 * 1024 * 1024):
            h.update(data)
    return h.hexdigest()


def car_targets(w, pca):
    for key, attr in {
        "view_neg": "Viewpoint2",
        "view_pos": "Viewpoint1",
        "color": "Color",
        "cube": "Cube",
        "grass": "Grass",
    }.items():
        from scripts import inference_edit_not_interface as legacy

        target, _ = legacy.edit(argparse.Namespace(edit_attribute=attr))
        idx, start, end, value = target
        yield key, attr, target
        centered = w[0, 0] - pca["mean"].cuda().flatten()
        coord = (centered @ pca["comp"][idx].cuda().flatten() / pca["std"][idx].cuda()).item()
        yield key + "_half", attr, (idx, start, end, (coord + value) / 2)


@torch.no_grad()
def verify(domain, args):
    from configs import data_configs

    from scripts import inference_edit as old_face
    from scripts import inference_edit_not_interface as old_gan

    is_car = domain == "car"
    fixtures = args.fixtures
    gallery = fixtures / f"{domain}-edits" if fixtures else None
    name = load_config(domain).checkpoint
    ckpt = args.weights / name
    saved = torch.load(ckpt, weights_only=True, map_location="cpu")
    opts = argparse.Namespace(**saved["opts"])
    opts.device = torch.device("cuda:0")
    opts.is_car = False
    opts.resize_outputs = False
    old = old_face.AFPSP(opts)
    old.load_state_dict(saved["state_dict"], strict=True)
    old = old.eval().requires_grad_(False).cuda()
    keys = len(saved["state_dict"])
    del saved
    modern = CLCAE.from_pretrained(domain, checkpoint=ckpt, device="cuda")
    assert keys == len(modern.model.state_dict())
    transform = data_configs.DATASETS[opts.dataset_type]["transforms"](opts).get_transforms()[
        "transform_inference"
    ]
    if fixtures:
        mean_img = fixtures / ("car-edits/mean.png" if is_car else "weights/image_avg.png")
        mean_npy = fixtures / ("car-src/car_mean.npy" if is_car else "weights/latent_avg.npy")
    else:
        config = load_config(domain)
        mean_img, mean_npy = config.avg_image_root, config.avg_latent_root
    with Image.open(mean_img) as mean:
        avg = transform(mean.convert("RGB")).unsqueeze(0).cuda()
    old.latent_avg = torch.from_numpy(np.load(mean_npy, allow_pickle=False)).cuda().view(1, 512)
    compare(old.latent_avg, modern.model.latent_avg)
    compare(avg, modern.mean)
    face_pca = {}
    if is_car:
        pca_path = (
            fixtures / "car-src/cars_pca.pt"
            if fixtures
            else Path(config.avg_image_root).with_name("cars_pca.pt")
        )
        old_gan.edit_paths["car_pca"] = str(pca_path)
        pca = torch.load(pca_path, weights_only=True, map_location="cpu")
    else:
        old_gan.edit_paths["ffhq_pca"] = str(args.reference / "editings/ganspace_pca/ffhq_pca.pt")
        for preset in ("eyes", "beard", "lip"):
            face_pca[preset] = old_gan.edit(argparse.Namespace(edit_attribute=preset))
        # The preset exists in inference_edit.py, but its CLI branch is unreachable.
        face_pca["white_hair"] = (57, 7, 10, -24), face_pca["eyes"][1]
        vectors = {
            k: torch.load(
                args.reference / "editings/interfacegan_directions" / f"{k}.pt",
                map_location="cuda",
                weights_only=True,
            )
            for k in ("age", "smile", "pose")
        }
    paths = sorted(
        p
        for p in (args.cars if is_car else args.faces).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not paths:
        raise ValueError("Missing inputs")
    stats = {"checkpoint": name, "sha256": checksums(ckpt), "strict_keys": keys, "images": []}
    print(domain, keys, "keys loaded", flush=True)
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            x = transform(image.convert("RGB")).unsqueeze(0).cuda()
        session = modern.invert(path)
        compare(x - avg, session.centered)
        sample = {"input": path.name, "sha256": checksums(path), "outputs": {}, "previews": {}}

        def check(key, expected, actual, sample=sample, i=i):
            sample["outputs"][key] = compare(expected, actual)
            if gallery and (is_car or key not in ("w", "wplus", *face_pca)):
                sample["previews"][key] = png_diff(actual, gallery / f"{i + 1:02}" / (key + ".png"))

        # Validate the same seven tensors consumed by the original loss function.
        for progress in (0.0, 0.5, 1.0):
            kw = {
                "resize": True,
                "randomize_noise": True,
                "interation": progress,
                "return_features": True,
            }
            torch.manual_seed(555 + i)
            ref = old(x, avg, **kw)
            torch.manual_seed(555 + i)
            new = modern.model(x, avg, **kw)
            sample.setdefault("forward", {})[str(progress)] = [
                compare(a, b) for a, b in zip(ref, new, strict=True)
            ]
        rgb, wp, w, feature, target, _ww_image, _w_image = old(
            x, avg, resize=True, randomize_noise=False, interation=1.0, return_features=True
        )
        for a, b in [
            (w, session.codes.w),
            (wp, session.codes.w_plus),
            (feature, session.codes.feature),
            (target, session.reference),
            (rgb, modern.render(session, resize=True)),
        ]:
            compare(a, b)
        # Recreate the previously verified native 4:3 export, avoiding the old
        # fixed 32:224 crop that is only valid after pooling to 256 square.
        for key, latent in [("w", w), ("wplus", wp), ("base", wp)]:
            inject = (
                [None] * 5 + [feature] + [None] * (old.num_layers - 5) if key == "base" else None
            )
            raw = old.decoder(
                [latent],
                input_is_latent=True,
                randomize_noise=False,
                features_in=inject,
                feature_scale=1.0,
            )[0]
            reference = raw[:, :, 64:448] if is_car else raw
            which = {"w": "w", "wplus": "w+", "base": "full"}[key]
            check(key, reference, modern.render(session, branch=which))
        if is_car:
            for key, attribute, params in car_targets(wp, pca):
                reference = old_gan.run_on_batch(x, avg, old, opts, 1.0, pca, params)[0][
                    :, :, 64:448
                ]
                check(key, reference, modern.render(session, attribute, params[-1]))
        else:
            for attr, vec in vectors.items():
                for factor in (-3, -2, -1, 1, 2, 3):
                    reference = old_face.run_on_batch(x, avg, old, opts, 1.0, vec, factor)[0]
                    check(f"{attr}_{factor:+d}", reference, modern.render(session, attr, factor))
            for attr, (params, pca) in face_pca.items():
                reference = old_gan.run_on_batch(x, avg, old, opts, 1.0, pca, params)[0]
                check(attr, reference, modern.render(session, attr))
        stats["images"].append(sample)
        print(domain, path.name, len(sample["outputs"]), "exact RGB outputs", flush=True)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "weights", "faces", "cars", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    report = {
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "fp32",
        "deterministic": True,
        "batch": 1,
        "reference": "55986ea75577a48a50e5f57302009dafbc0d8919",
    }
    for domain in ("ffhq", "car"):
        report[domain] = verify(domain, args)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
