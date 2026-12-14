# Prosthesis Cable Vision

A computer vision pipeline that tracks the two control cables on a body-powered prosthesis test rig. Given a sequence of ZED 2i stereo pairs, it detects the visible cable paths, estimates how their lengths change during gripper motion, and exports an annotated stereo image and a 3D OBJ for each pair.

![Stereo pair with the detected control cables overlaid](docs/stereo-detection.jpg)

*Demo frame 11. Green and magenta trace the two cables. The yellow box marks the prosthesis and the blue box marks the cable search region.*

## Run the demo

Use Python 3.10–3.13. The recorded data and calibration are included, so the demo runs without a camera or a display.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/main.py
```

The CLI prints a Russian-language summary of six three-frame trials and writes JPEG overlays to `artifacts/` and OBJ polylines to `artifacts/models/`. To inspect one trial and see both views' measurements:

```bash
python code/main.py compare --data-dir data/demo/images --moments 10-12 --verbose
```

## How it works

1. Segment the prosthesis in each view, then derive two cable guides from its contour.
2. Refine each guide using the cable mask. Measure the detected polylines and average their pixel lengths across the two views.
3. Use the stereo projection matrices to triangulate the cable endpoints. Their 3D distance in millimetres serves as a secondary estimate.
4. Resample both 2D cable paths and triangulate corresponding samples to export an approximate 3D polyline for each cable.

| Module | Responsibility |
|---|---|
| [processing.py](code/processing.py) | OpenCV segmentation, cable tracing, stereo triangulation and OBJ export |
| [analysis_runner.py](code/analysis_runner.py) | Stereo-pair discovery, length comparison and result summaries |
| [app_config.py](code/app_config.py) | Detector parameters and projection matrices |
| [capture.py](code/capture.py) | Interactive stereo capture with a ZED 2i |

## Evaluation

The [demo dataset](data/demo/README.md) contains 18 stereo pairs, covering six rig configurations with three gripper states each. The program detected the expected shortening in **8 of 12 cable comparisons**. Both cables showed the expected shortening in **4 of 6 configurations**. The comparison uses the change in average 2D length from the open to the closed gripper.

For the elbow-bent configuration in the example command, both estimates show shortening from frame 10 (open) to frame 12 (closed).

| Cable | Change in mean 2D path length | Change in 3D endpoint distance |
|---|---:|---:|
| Outer | −6.9 px | −7.57 mm |
| Inner | −4.4 px | −18.01 mm |

The experiment uses one rig, a white background and a fixed camera. The detector depends on this setup. The capture protocol provides the expected direction of change. Absolute cable lengths were never independently measured, and the 3D estimates depend on point correspondence and the simplified camera model.

## Capture your own stereo pairs

Use a GUI-enabled OpenCV installation in a separate environment for live capture:

```bash
python3 -m venv .venv-camera
.venv-camera/bin/python -m pip install numpy==2.2.6 opencv-python==4.12.0.88
.venv-camera/bin/python code/capture.py --camera 0 --start-moment 1
```

Press Space to save each side-by-side stereo frame as two images in `data/captured/`. Press Q or Esc to exit. To compare your captures, provide the HD calibration file for your camera:

```bash
python code/main.py compare --data-dir data/captured --calibration path/to/zed.conf
```

## Author and license

Daniil Rudnev. Developed from a university computer vision project. The source code is licensed under [GPL-2.0-only](LICENSE).
