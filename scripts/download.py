"""Fetch the unmodified CLCAE release files. Verify SHA-256 before installation."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import Request, urlopen

MODELS = {
    "ffhq": (
        "best_model_face2.pt",
        "1gCsF8mHxjhExswCchz7UpXfe-NvAhIm9",
        "5ccc8bbf3dd956abc71495472051430cf880dc4af2811660b2280d3c1ab0e364",
    ),
    "car": (
        "best_model_car.pt",
        "1pd8M8CZoZWx_YkJzXTSJsCk-J41dtGmt",
        "c620ea7c7e9a82ec4488815d4a472a9907e240221b00bc49ede605df524eec7f",
    ),
}


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(2**22):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch in {path}. Check the file before using it.")
    print(f"Verified {path}  {expected}", flush=True)


def download(domain, directory, check_only=False, source="hf"):
    name, drive_id, digest = MODELS[domain]
    path = directory / name
    if path.exists() or check_only:
        verify(path, digest)
        return
    directory.mkdir(parents=True, exist_ok=True)
    if source == "hf":
        url = f"https://huggingface.co/KumaPower/CLCAE/resolve/main/{name}"
    else:
        url = (
            f"https://drive.usercontent.google.com/download?export=download&id={drive_id}&confirm=t"
        )
    tmp = path.with_suffix(".pt.part")
    print(f"Downloading {name} from {url}", flush=True)
    try:
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as response:
            if "html" in response.headers.get_content_type():
                raise RuntimeError(f"The host returned a web page. Download {name} via the README.")
            with tmp.open("wb") as file:
                while block := response.read(2**22):
                    file.write(block)
        verify(tmp, digest)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=[*MODELS, "all"])
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--source", choices=("hf", "drive"), default="hf")
    args = parser.parse_args()
    for domain in MODELS if args.domain == "all" else [args.domain]:
        download(domain, args.weights_dir, args.verify_only, args.source)
