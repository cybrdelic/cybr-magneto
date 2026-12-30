"""Rotor paths in simulated seconds. Lengths are mm and remanence is in T."""

import numpy as np


def ease(t, a, b):
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def carrier(t):
    # Same-polarity, 25 mm discs mounted 28 mm apart.
    angle = 2 * np.pi * (t - 0.64) / 2.37 - 0.42
    x, z = 14 * np.cos(angle), 14 * np.sin(angle)
    d = (
        33
        - 18.7 * ease(t, 0.10, 0.72)
        + 1.35 * ease(t, 1.22, 1.70)
        - 1.5 * ease(t, 1.96, 2.45)
        + 20 * ease(t, 2.95, 3.45)
    )
    disc = np.tile([12.5, 3.0, 1.30], (len(t), 1))
    return np.column_stack([disc, d, x, z, disc, d, -x, -z])


def precession(t):
    # Rotate a tilted axis once about vertical. Ease tilt in and out.
    tilt = np.radians(12.0) * ease(t, 0.55, 1.04) * (1 - ease(t, 2.88, 3.22))
    phase = 2 * np.pi * (t - 0.84) / 2.15 - 0.5
    depth = (
        67.0
        - 19.5 * ease(t, 0, 0.67)
        + 2.1 * ease(t, 1.0, 1.45)
        + 24.0 * ease(t, 3.0, 3.47)
    )
    return np.column_stack(
        [
            np.tile([45.0, 5.0, 1.3], (len(t), 1)),
            depth,
            np.sin(tilt) * np.cos(phase),
            np.cos(tilt),
            np.sin(tilt) * np.sin(phase),
        ]
    )


def parked(t):
    pose = np.zeros((len(t), 6))
    pose[:, 1] = 80.0
    field = np.zeros((len(t), 5))
    field[:, 3] = -3.2
    return pose, field


DRIVES = {"carrier": (carrier, "--pair"), "precession": (precession, "--tilt")}
