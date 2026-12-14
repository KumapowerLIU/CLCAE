"""CLI for reproducible editing of one file or a directory tree."""

import argparse
from pathlib import Path

from .config import DOMAINS


def inputs(path: Path):
    if path.is_file():
        return [(path, Path())]
    if not path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {path}")
    files = sorted(
        p
        for p in path.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}
    )
    if not files:
        raise ValueError(f"No images in {path}")
    # Keep the original extension in the folder name to distinguish foo.jpg and foo.png.
    return [(p, p.relative_to(path)) for p in files]


def run(args):
    from .pipeline import CLCAE

    sources = inputs(args.input)
    if args.input.is_dir() and args.output.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("Use an output directory outside the input tree")
    pipe = CLCAE.from_pretrained(args.domain, checkpoint=args.checkpoint, device=args.device)
    editing = args.command == "edit"
    if editing and args.attribute not in pipe.directions:
        raise ValueError(f"Supported edits: {', '.join(pipe.directions)}")
    for source, relative in sources:
        out = args.output / relative
        out.mkdir(parents=True, exist_ok=True)
        latent = pipe.invert(source)

        def save(name, result, out=out, source=source):
            path = out / f"{name}.png"
            if path.resolve() == source.resolve():
                raise ValueError(f"Refusing to overwrite the input {source}")
            result.save(path)
            print(path)

        save("inversion", pipe.reconstruct(latent, resize=args.resize))
        if editing:
            for factor in args.factor or [None]:
                name = args.attribute if factor is None else f"{args.attribute}_{factor:+g}"
                save(name, pipe.edit(latent, args.attribute, factor, resize=args.resize))
        elif args.branches:
            for key, branch in (("w", "w"), ("wplus", "w+")):
                save(key, pipe.reconstruct(latent, branch=branch, resize=args.resize))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="clcae", description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    for command in ("invert", "edit"):
        sub = modes.add_parser(command)
        sub.add_argument("--domain", choices=DOMAINS, required=True)
        sub.add_argument("--input", type=Path, required=True, help="One RGB image or a directory")
        sub.add_argument("--output", type=Path, required=True)
        sub.add_argument("--checkpoint", type=Path, help="Override the default model file")
        sub.add_argument("--device", help="Default: CUDA when available, otherwise CPU")
        sub.add_argument(
            "--resize", action="store_true", help="Output the 256-wide evaluation crop"
        )
        if command == "edit":
            sub.add_argument("--attribute", required=True, type=str.lower)
            sub.add_argument(
                "--factor", nargs="+", type=float, help="InterFaceGAN step or GANSpace target(s)"
            )
        else:
            sub.add_argument("--branches", action="store_true", help="Also render W and W+")
    args = parser.parse_args(argv)
    try:
        run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
