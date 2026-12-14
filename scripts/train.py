"""Run a CLCAE training stage with Python or torchrun."""

import argparse
import json
import sys
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clcae.config import DOMAINS, STAGES, load_config


def setting(value):
    key, sep, raw = value.partition("=")
    if not sep or not key or not raw:
        raise argparse.ArgumentTypeError("Expected key=value")
    if key in {
        "domain",
        "stage",
        "dataset_type",
        "train_inversion",
        "train_contrastive",
        "use_ddp",
    }:
        raise argparse.ArgumentTypeError(f"{key} is derived from the stage or launch command")
    try:
        parsed = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    # YAML 1.1 leaves numbers such as 1e-4 as strings.
    if isinstance(parsed, str) and "e" in raw.lower():
        try:
            parsed = float(raw)
        except ValueError:
            pass
    if parsed is not None and not isinstance(parsed, (str, bool, float, int)):
        raise argparse.ArgumentTypeError("Settings must be scalar values")
    return key, parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--domain", required=True, choices=DOMAINS)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--exp-dir", help="Defaults to runs/DOMAIN/STAGE")
    parser.add_argument(
        "--set",
        type=setting,
        metavar="KEY=VALUE",
        action="append",
        default=[],
        help="Override a configuration value. Repeat for multiple settings.",
    )
    parser.add_argument("--resume", type=Path, help="Resume from a full checkpoints/last.pt")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Show resolved settings and exit before loading data or models.",
    )
    args = parser.parse_args(argv)
    overrides = dict(args.set)
    if args.exp_dir:
        overrides["exp_dir"] = args.exp_dir
    try:
        opts = load_config(args.domain, args.stage, overrides)
    except ValueError as exc:
        parser.error(str(exc))
    if args.print_config:
        print(json.dumps(vars(opts), indent=2))
        return

    from clcae.training import train

    train(opts, args.stage, resume=args.resume, device=args.device)


if __name__ == "__main__":
    main()
