"""Check the device kernel independently of the volume solver."""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .build import require_solver, runtime
from .drives import carrier


def check_field():
    with tempfile.TemporaryDirectory() as tmp:
        cases = carrier(np.array([0, 75, 115, 163, 227, 270]) / 90).astype("<f4")
        compare(cases, Path(tmp))


def compare(cases, directory):
    """Compare device field against direct quadrature over all four pole faces."""
    rng = np.random.default_rng(28)
    points = rng.uniform([-28, -6.9, -28], [28, 7, 28], (256, 3)).astype("<f4")
    with (directory / "points.bin").open("wb") as f:
        for case in cases:
            case.astype("<f4").tofile(f)
            points.tofile(f)
    subprocess.run(
        [require_solver(), "--pair-test"],
        cwd=directory,
        env=runtime(),
        check=True,
    )
    actual = np.fromfile(directory / "fields.bin", "<f4").reshape(len(cases), 256, 3)
    u, w = np.polynomial.legendre.leggauss(32)
    theta = np.arange(128) * np.pi / 64
    expected = np.zeros(actual.shape)
    for field, case in zip(expected, cases):
        for radius, thick, br, depth, cx, cz in case.astype(float).reshape(2, 6):
            r = radius * (1 + u[:, None]) / 2
            area = r * w[:, None] * (radius / 2) * (2 * np.pi / len(theta))
            px, pz = cx + r * np.cos(theta), cz + r * np.sin(theta)
            for i, (x, y, z) in enumerate(points.astype(float)):
                dx, dz = x - px, z - pz
                for dy, sign in [(y + depth, 1), (y + depth + thick, -1)]:
                    kernel = area / (dx * dx + dz * dz + dy * dy) ** 1.5
                    field[i] += (
                        sign
                        * br
                        / (4e-4 * np.pi * 4 * np.pi)
                        * np.array(
                            [
                                (kernel * dx).sum(),
                                kernel.sum() * dy,
                                (kernel * dz).sum(),
                            ]
                        )
                    )
    error = np.linalg.norm(actual - expected, axis=2).max()
    print("Max applied field error (kA/m)", error)
    if not error < 0.001:
        raise ValueError("Applied field mismatch")
