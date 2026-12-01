"""Command-line entry points for the same public SDK used by UNCANE Lab."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .artifacts import ArtifactSpec, fetch, inspect_gguf
from .backend import capabilities
from .diagnostics import sanitized
from .experiment import Lab, load_config
from .ranking import compare, leaderboard
from .runtime import runtime


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="uncane")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("file", type=Path)
    acquire = commands.add_parser("fetch")
    acquire.add_argument("spec", type=Path)
    acquire.add_argument("--cache", type=Path, default=Path("artifacts"))
    commands.add_parser("runtime")
    commands.add_parser("optimize")
    for name in ("benchmark", "report"):
        command = commands.add_parser(name)
        command.add_argument("config", type=Path)
        command.add_argument("--output", type=Path, default=Path("runs"))
        command.add_argument("--commit", default="")
        if name == "benchmark":
            command.add_argument("--server", type=Path, required=True)
            command.add_argument("--cache", type=Path, default=Path("artifacts"))
    relative = commands.add_parser("compare")
    relative.add_argument("candidate", type=Path)
    relative.add_argument("baseline", type=Path)
    relative.add_argument("--cross-family", action="store_true")
    rank = commands.add_parser("leaderboard")
    rank.add_argument("models", type=Path)
    rank.add_argument("weights", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_gguf(args.file)
        elif args.command == "fetch":
            result = asdict(fetch(ArtifactSpec(**load_config(args.spec)), args.cache))
        elif args.command == "runtime":
            result = runtime() | {"capabilities": capabilities()}
        elif args.command == "optimize":
            parser.error("Original UNCANE precision allocation is unavailable")
        elif args.command == "compare":
            result = compare(load_config(args.candidate), load_config(args.baseline), args.cross_family)
        elif args.command == "leaderboard":
            result = leaderboard(json.loads(args.models.read_text(encoding="utf-8")), load_config(args.weights))
        else:
            lab = Lab(load_config(args.config), args.output, args.commit)
            if args.command == "benchmark":
                lab.phase("benchmark", lambda: lab.execute(args.server, args.cache))
            result = str(lab.export())
        print(json.dumps(result, indent=2, default=str, allow_nan=False))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"uncane: {sanitized(str(error))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
