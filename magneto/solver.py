"""Input streams, simulation and validation for the 64 mm bath."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from .build import require_solver, runtime
from .drives import DRIVES, parked

STEPS, RATE, FRAMES = 9, 90, 324
SHAPE = (72, 192, 192)
FRAME_BYTES = int(np.prod(SHAPE)) * 2
TENSION = 17.5


def inputs(name, frames):
    if not 1 <= frames <= FRAMES:
        raise ValueError(f"Choose 1 to {FRAMES} frames")
    t = np.arange(frames * STEPS) / (STEPS * RATE)
    lower, _ = DRIVES[name]
    seed = gaussian_filter(
        np.random.default_rng(153).standard_normal(SHAPE[1:]), 1.45, mode="wrap"
    )
    return {
        "lower.bin": lower(t).astype("<f4"),
        "path.bin": np.hstack(parked(t)).astype("<f4"),
        "seed.bin": ((seed - seed.mean()) * 0.016 / seed.std()).astype("<f4"),
    }


def solve(name, frames, directory):
    exe = require_solver()
    streams = inputs(name, frames)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError(
            f"Choose a fresh output directory. {directory} is not empty."
        )
    if shutil.disk_usage(directory).free < FRAME_BYTES * frames + 2**24:
        raise OSError("Insufficient free disk space for this simulation")
    for filename, values in streams.items():
        values.tofile(directory / filename)
    mode = DRIVES[name][1]
    with (directory / "solver.log").open("w") as log:
        subprocess.run(
            [
                exe,
                str(STEPS),
                str(frames),
                "1",
                "1",
                "1",
                "0",
                "1",
                "seed.bin",
                str(TENSION),
                mode,
            ],
            cwd=directory,
            env=runtime(),
            stdout=log,
            check=True,
        )
    verify(name, directory, frames)


def volume(directory):
    path = directory / "fluid.bin"
    n, remainder = divmod(path.stat().st_size, FRAME_BYTES)
    if remainder or not 1 <= n <= FRAMES:
        raise ValueError("Invalid volume length")
    return np.memmap(path, "<i2", "r", shape=(n, *SHAPE))


def top_map(frame):
    """Highest liquid-to-air crossing in mm, interpolated between cell centers."""
    k = SHAPE[0] - 1 - (frame[::-1] < 0).argmax(axis=0)
    if np.any(k == SHAPE[0] - 1):
        raise ValueError("Missing surface or liquid at the ceiling")
    a, b = np.take_along_axis(frame, np.stack([k, k + 1]), axis=0).astype("f")
    return (k + 0.5 + a / (a - b)) / 3 - 7


def verify(name, directory, frames=None):
    data = volume(directory)
    if frames is not None and len(data) != frames:
        raise ValueError("Missing frames")
    for file, values in inputs(name, len(data)).items():
        np.testing.assert_array_equal(
            np.fromfile(directory / file, "<f4"), values.ravel()
        )
    with (directory / "solver.log").open() as log:
        if f"tension_mN_m {TENSION}" not in log.readline():
            raise ValueError("Unexpected material")
        stats = np.loadtxt(log, ndmin=2)
    if stats.shape != (len(data), 8) or not np.isfinite(stats).all():
        raise ValueError("Invalid solver telemetry")
    np.testing.assert_array_equal(stats[:, 0], np.arange(len(data)))
    drift = np.max(np.abs(stats[:, 6] - stats[0, 6]))
    if (
        np.abs(stats[:, 2]).max() > 0.01
        or stats[:, 5].max() > 0.15
        or drift > 4e-5
        or stats[:, 7].min() < 0
    ):
        raise ValueError(
            "Surface, magnetic residual or fraction transport out of tolerance"
        )
    print(
        f"{len(data)} samples, maximum fraction-equivalent depth drift {drift:.8f} mm"
    )
    if len(data) == FRAMES:
        if stats[-1, 1] >= 0.5:
            raise ValueError("Incomplete release")
        measure(data, name)


def measure(data, name):
    z, x = (np.mgrid[:192, :192] - 95.5) / 3
    r = np.hypot(x, z)
    pair = name == "carrier"
    order = 2 if pair else 1
    moment = (x + 1j * z) ** order
    start, end, radius = (75, 268, 25) if pair else (96, 258, 23)
    angles, counts = [], []
    for i, frame in enumerate(data):
        h = top_map(frame)
        if h[r >= 27].max() >= 3.85:
            raise ValueError("Insufficient clearance under the viewing plate")
        if start <= i <= end:
            w = np.maximum(0, h - 1) ** 2 * (r < radius)
            if w.sum() == 0:
                raise ValueError("No elevated surface")
            m = np.sum(w * moment)
            if not pair and abs(m) / w.sum() <= 2:
                raise ValueError("Insufficient off-axis displacement")
            angles.append(np.angle(m))
            counts.append(np.count_nonzero((h == maximum_filter(h, 11)) & (w > 0)))
    travel = np.degrees(np.diff(np.unwrap(angles)).sum()) / order
    print(
        f"Pattern sweep {travel:.1f} degrees, median local maxima {np.median(counts):g}"
    )
    if travel < (270 if pair else 240) or (pair and np.median(counts) < 4):
        raise ValueError("Pattern did not follow the rotor")
