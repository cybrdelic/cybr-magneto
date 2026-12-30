"""Public command line for the two rotor experiments."""

import argparse
from pathlib import Path

from .build import build
from .drives import DRIVES
from .field import check_field
from .solver import FRAMES, solve, top_map, verify, volume


def main():
    root = argparse.ArgumentParser(prog="python -m magneto", description=__doc__)
    commands = root.add_subparsers(dest="action", required=True)
    p = commands.add_parser("build", help="compile the CUDA solver")
    p.add_argument(
        "--arch", default="native", help="NVCC GPU architecture (default native)"
    )
    commands.add_parser(
        "field-test", help="compare pair fields with four independent pole integrals"
    )
    for action in ("solve", "verify", "preview"):
        p = commands.add_parser(action)
        p.add_argument("experiment", choices=DRIVES)
        p.add_argument(
            "--out", type=Path, help="run directory, default runs/<experiment>"
        )
        if action == "solve":
            p.add_argument(
                "--frames",
                type=int,
                default=FRAMES,
                help="number of samples starting at t=0",
            )
        if action == "preview":
            p.add_argument(
                "--frame",
                type=int,
                default=-1,
                help="zero-based sample index (default last)",
            )
    args = root.parse_args()
    if args.action == "build":
        return build(args.arch)
    if args.action == "field-test":
        return check_field()
    directory = args.out or Path("runs") / args.experiment
    if args.action == "solve":
        solve(args.experiment, args.frames, directory)
    elif args.action == "verify":
        verify(args.experiment, directory)
    else:
        import numpy as np
        from PIL import Image

        data = volume(directory)
        i = args.frame if args.frame != -1 else len(data) - 1
        if not 0 <= i < len(data):
            root.error(f"Frame must be between 0 and {len(data) - 1}")
        h = top_map(data[i])
        # Fixed calibration so frames can be compared directly.
        pixels = np.clip((h + 2) * 255 / 10, 0, 255).round().astype(np.uint8)
        dest = directory / f"height-{i:03d}.png"
        Image.fromarray(pixels).save(dest)
        print(f"{dest} | {h.min():.3f} to {h.max():.3f} mm")


if __name__ == "__main__":
    main()
