# CYBR Magneto

A CUDA ferrofluid solver for studying how moving permanent magnets reshape a shallow bath. The code computes the applied field from the magnets' geometry, iterates the induced field inside the liquid, and transports the free surface on a 3D grid.

Two experiments use the same 64 mm bath and the same initial perturbation.

| Experiment | Drive | What to look for |
| --- | --- | --- |
| `carrier` | Two 25 mm discs spaced 28 mm apart, rotating together | Two groups of peaks track the rotor, change shape and settle as it retracts |
| `precession` | One 90 mm disc tilted up to 12° | A moving high side travels around the bath as the axis turns |

The simulation and height preview run independently of Cybr Grass and CybrVybe. A separate [CybrVybe adapter](cybrvybe/README.md) exports the liquid surface, machined viewing port, lighting and camera for hardware ray tracing.

## Quick start

Tested on Windows with Python 3.12, CUDA Toolkit 12.9, Visual Studio 2022 C++ build tools and an NVIDIA RTX 4060 Laptop GPU. Use an x64 Developer shell with `nvcc` and `cl` available. From a regular PowerShell session you can also set `VCVARS64` to the full path of your Visual Studio `vcvars64.bat`.

Run the following from the repository root. The first two commands work on a CPU. Building and running the solver require a CUDA GPU and cuFFT.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m magneto build
python -m magneto field-test
python -m magneto solve carrier --frames 12 --out runs/smoke
python -m magneto preview carrier --out runs/smoke
```

The short run checks the start of the simulation. It ends before the spikes develop. The default build targets the local GPU. To select a specific target, use a flag such as `--arch sm_89` with the build command.

## Reproduce an experiment

```powershell
python -m magneto solve carrier
python -m magneto verify carrier
python -m magneto preview carrier --frame 145

python -m magneto solve precession
python -m magneto preview precession --frame 145
```

Each full run stores 324 samples at 90 Hz with nine substeps per sample. That gives 3.6 seconds of simulated time and about 1.60 GiB of volume data per experiment. This is an offline solve. Choose a fresh directory with `--out` for each repeat and use the same path with `verify` and `preview`.

| Output under `runs/<experiment>/` | Contents |
| --- | --- |
| `fluid.bin` | Signed distance in 1/1024-cell units, little-endian int16, shape `(samples, 72, 192, 192)` in time, y, z, x order. Negative inside the liquid. |
| `lower.bin`, `path.bin`, `seed.bin` | Lower magnet poses, parked upper probe and starting surface perturbation |
| `solver.log` | Per-sample diagnostics including interface height, speed, magnetic residual and volume drift |
| `height-145.png` | A single 192 × 192 height measurement. Black is −2 mm or lower and white is +8 mm or higher. |

For analysis, map the output without loading the whole run into memory.

```python
from pathlib import Path
from magneto.solver import top_map, volume

states = volume(Path("runs/carrier"))
height_mm = top_map(states[145])
print(height_mm.min(), height_mm.max())
```

## What the checks establish

- `field-test` compares the actual CUDA kernel for both magnets with a separate integral over four pole faces at six rotor poses and 256 positions each.
- `solve` verifies the generated input streams, frame count, solver diagnostics and volume drift. `verify` repeats those checks on disk. Full runs also check viewing-port clearance, movement of the elevated pattern and release.
- The simulation uses prescribed magnet motion, idealized material properties and approximate boundary conditions. It has no motor dynamics or experimental calibration. Pattern rotation does not measure how far a fluid particle traveled.

See [model and validation](docs/model.md) for equations, assumptions and interpretation. The repository contains source and tests. Rendered footage, audio, engine binaries and simulation caches are excluded.
