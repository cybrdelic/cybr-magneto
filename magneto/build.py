"""Build the fixed-resolution solver with the local CUDA toolkit."""

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
SOLVER = BUILD / ("magneto.exe" if os.name == "nt" else "magneto")


def runtime():
    env = os.environ.copy()
    if cuda := env.get("CUDA_PATH"):
        env["PATH"] = str(Path(cuda) / "bin") + os.pathsep + env["PATH"]
    return env


def build(arch="native"):
    nvcc = shutil.which("nvcc", path=runtime()["PATH"])
    if not nvcc:
        raise SystemExit("Install the CUDA toolkit and add nvcc to PATH.")
    BUILD.mkdir(exist_ok=True)
    args = [
        nvcc,
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        f"-arch={arch}",
        "-DWIDTH=192",
        "-DSPAN_MM=64",
        "-DFISHING",
        "-DCONSERVATIVE",
        "-DLOWER_MAGNET",
        "../cuda/volume.cu",
        "-lcufft",
        "-o",
        SOLVER.name,
    ]
    if os.name == "nt" and not shutil.which("cl"):
        vc = os.environ.get("VCVARS64")
        if not vc or not Path(vc).is_file():
            raise SystemExit(
                "Run from an x64 Developer shell or set VCVARS64 to vcvars64.bat."
            )
        args = ["cmd.exe", "/d", "/c", "call", vc, "&&", *args]
    subprocess.run(args, cwd=BUILD, check=True, env=runtime())
    print(SOLVER)


def require_solver():
    if not SOLVER.is_file():
        raise SystemExit("Run python -m magneto build first.")
    return SOLVER
