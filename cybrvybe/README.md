# Optional CybrVybe integration

The solver and Python tests have no engine dependency. The exporter needs OpenCV and scikit-image. From the repository root, after running the Carrier experiment, use

```powershell
python -m pip install -r cybrvybe/requirements.txt
python -m cybrvybe.export carrier
```

The exporter verifies the saved run and writes a dynamic triangle stream, a turned viewing-port mesh, a lens stream and linear HDR lighting to `build/render`. Use `--source` for a different run directory and `--work` for another render directory. Short runs export all samples. A full run drops the first 24 samples and exports 300 frames.

## External host

The C++ adapter requires a compatible local CybrVybe source build with the scene, gameplay camera and headless renderer interfaces used by [rt.cpp](rt.cpp). It is outside the default Python and CUDA build. This repository does not distribute the engine, shaders or NVIDIA runtime.

1. Use `rt.cpp` as the executable entry point with the engine's libraries, include paths, compile definitions and C++20 settings. Exclude the engine's normal application entry points. Define `FISHING` for the streamed liquid mesh and viewing plate. The example below calls the resulting executable `magneto-rt.exe`.
2. Make the matching runtime DLLs and shaders available to the host. Use the generated render directory as its working directory.
3. On an RTX system with DLSS Ray Reconstruction available, send the experiment name and the exported frame count over standard input.

```powershell
Set-Location build/render
"carrier 300" | .\magneto-rt.exe --aperture 1920 0.83
```

The host writes `carrier.rgba` and per-frame RR flags and GPU timings in `carrier.csv`. A complete stream at 1920 × 960 should contain 2,211,840,000 bytes. For a simple silent preview at one-third speed, use FFmpeg.

```powershell
ffmpeg -f rawvideo -pixel_format rgba -video_size 1920x960 -framerate 30 -i carrier.rgba -an -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart carrier.mp4
```

The camera is fixed 135 mm from its target with a 53 mm lens. Surface normals use smoothed distance gradients. Beyond the 54 mm opening the mesh blends to a flat continuation under the cover. Lighting, material response and camera settings are authored for the shot. No audio, finishing grade or external HDR image is required.
