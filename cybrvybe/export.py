"""Write aperture, linear HDR lights, camera samples and triangle streams for CybrVybe."""

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from magneto.drives import DRIVES, ease
from magneto.solver import FRAMES, SHAPE, verify, volume

W = SHAPE[-1]


def aperture(work):
    """Turned viewing port. Millimetres, spindle axis +Y, bore radius 27 mm."""
    # Underside, eased bore, 45-degree edge break, recessed witness line,
    # radiused shoulder, clearance joint, and flush instrument deck.
    profile = [(148, 3.85), (29, 3.85), (27.22, 3.85)]

    def arc(r, y, a, b, rad):
        for t in np.linspace(np.deg2rad(a), np.deg2rad(b), 9)[1:]:
            profile.append((r + rad * np.cos(t), y + rad * np.sin(t)))

    arc(27.22, 4.07, -90, -180, 0.22)
    profile.extend(
        [
            (27, 4.14),
            (27.015, 4.19),
            (27.27, 4.445),
            (27.33, 4.46),
            (27.48, 4.46),
            (27.72, 4.46),
            (27.94, 4.46),
            (28.0, 4.46),
            (28.03, 4.45),
            (28.09, 4.39),
            (28.15, 4.45),
            (28.18, 4.46),
            (28.26, 4.46),
            (28.58, 4.46),
            (28.96, 4.46),
            (29.20, 4.46),
        ]
    )
    arc(29.20, 4.28, 90, 0, 0.18)
    profile.extend(
        [
            (29.38, 4.18),
            (29.40, 4.13),
            (29.46, 4.115),
            (29.59, 4.115),
            (29.61, 4.15),
            (29.61, 4.25),
        ]
    )
    arc(29.74, 4.25, 180, 90, 0.13)
    profile.extend(
        [(29.93, 4.38), (31.1, 4.38), (40.0, 4.38), (95.0, 4.38), (148.0, 4.38)]
    )
    r, y = np.array(profile).T
    n = 768
    theta = np.arange(n) * 2 * np.pi / n
    coords = np.stack(
        [
            r[:, None] * np.cos(theta),
            y[:, None] + np.zeros(n),
            r[:, None] * np.sin(theta),
        ],
        axis=2,
    )
    # Smooth the turning profile by bisecting adjacent unit tangents.
    ds = np.diff(np.array(profile), axis=0)
    ds /= np.linalg.norm(ds, axis=1, keepdims=True)
    dr, dy = (np.vstack([ds[0], ds]) + np.vstack([ds, ds[-1]])).T
    normals = np.stack(
        [
            -dy[:, None] * np.cos(theta),
            dr[:, None] + np.zeros(n),
            -dy[:, None] * np.sin(theta),
        ],
        axis=2,
    )
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    verts = np.concatenate((coords, normals), axis=2).reshape(-1, 6).astype("<f4")
    a = np.arange((len(r) - 1) * n).reshape(-1, n)
    b = np.roll(a, -1, axis=1)
    indices = (
        np.stack([a, b, a + n, b, b + n, a + n], axis=2).reshape(-1, 3).astype("<u4")
    )
    with (work / "aperture.bin").open("wb") as stream:
        np.array([len(verts), len(indices)], "<u4").tofile(stream)
        verts.tofile(stream)
        indices.tofile(stream)
    return verts, indices


def mesh(sdf):
    from scipy.ndimage import map_coordinates
    from skimage.measure import marching_cubes

    # Extend the edge into a level bath outside the active picture.
    z, x = np.mgrid[:W, :W].astype("f") - (W - 1) / 2
    # Outside the clear aperture only. Keep the solved circular window
    # intact and extend into a level bath under the instrument deck.
    f = ease(np.hypot(z, x), 81, 94)
    if np.any(sdf[51:] <= 0):
        raise ValueError("Liquid above covered mesh volume")
    q = sdf[10:55].astype("f") / 1024
    # Smooth the shading gradients over a fraction of one cell.
    q = q + (np.arange(-10.5, len(q) - 10.5, dtype="f")[:, None, None] - q) * f[None]
    v, faces, _, _ = marching_cubes(
        q, 0.0, gradient_direction="ascent", method="lorensen"
    )
    if len(faces) > 180000:
        raise ValueError("triangle budget")
    g = np.gradient(gaussian_filter(q, 0.61))
    n = np.stack(
        [map_coordinates(g[j], v.T, order=1, mode="nearest") for j in (2, 0, 1)], axis=1
    )
    n /= np.maximum(1.0e-8, np.linalg.norm(n, axis=1, keepdims=True))
    v = (v[:, [2, 0, 1]] - np.array([95.5, 10.5, 95.5], "f")) / 3
    for j in (0, 2):
        a = v[:, j]
        v[:, j] = a + np.sign(a) * 13 * np.maximum(0, (np.abs(a) - 30.8)) ** 3
    i, j, k = faces[0]
    if np.dot(np.cross(v[j] - v[i], v[k] - v[i]), n[i]) < 0:
        faces = faces[:, ::-1]
    pts = np.column_stack([v, n]).astype("<f4")
    if not np.isfinite(pts).all():
        raise ValueError("bad normals")
    return (
        np.array([len(pts), len(faces)], "<u4").tobytes()
        + pts.tobytes()
        + faces.astype("<u4").tobytes()
    )


def dome(work, name):
    import cv2

    a = np.radians((np.arange(2048, dtype="f") + 0.5) * 360 / 2048 - 180)[None, :]
    b = 90 - (np.arange(1024, dtype="f")[:, None] + 0.5) * 180 / 1024
    out = np.full((1024, 2048, 3), 0.025, "f")

    def strip(az, w, e, h, rgb, k=2):
        d = 2 * (1 - np.cos(a - np.radians(az))) / np.radians(w) ** 2
        out[:] += np.exp(-d - abs((b - e) / h) ** k)[:, :, None] * np.array(rgb, "f")

    strip(82, 51, 12, 16, [0.85, 1.34, 1.93])
    strip(-100, 50, 3, 12, [0.54, 0.63, 0.8])
    strip(-78, 28, 10, 5, [17, 20, 26], 4)
    strip(45, 17, 9, 20, [38, 24, 13], 4)
    strip(140, 16, 25, 20, [32, 17, 8], 4)
    strip(-162, 17, 19, 29, [16, 26, 39], 4)
    strip(-21, 24, 46, 6, [69, 78, 94], 4)
    strip(156, 42, 48, 5, [58, 64, 73], 4)
    strip(105, 7, -9, 27, [9, 12, 15], 4)
    strip(8, 18, -5, 14, [6, 5, 4])
    strip(171, 11, 3, 28, [7, 10, 12])
    strip(-85, 24, 56, 9, [19, 25, 34], 4)
    if not cv2.imwrite(str(work / (name + ".hdr")), out[:, :, ::-1]):
        raise OSError("dome")


def export(name, source, work):
    verify(name, source)
    data = volume(source)
    # A complete take drops 24 warm-up samples. Short runs export all states.
    frames = data[24:] if len(data) == FRAMES else data
    work.mkdir(exist_ok=True, parents=True)
    aperture(work)
    dome(work, name)
    shutil.copyfile(work / (name + ".hdr"), work / "window.hdr")
    with (work / (name + ".mesh")).open("wb") as out:
        for frame in frames:
            out.write(np.array([0, 80, 0], "<f4").tobytes())
            out.write(mesh(frame))
    lens = np.tile([-0.18, 0.606, 0, 2, 0, 135, 53, 8.5, -0.29, 0], (len(frames), 1))
    np.savetxt(work / (name + ".lens"), lens, fmt="%.7f")
    print(f"{name} {len(frames)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=DRIVES)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--work", type=Path, default=Path("build/render"))
    args = parser.parse_args()
    export(args.experiment, args.source or Path("runs") / args.experiment, args.work)
