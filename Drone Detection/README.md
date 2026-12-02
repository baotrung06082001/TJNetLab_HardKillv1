# Guide: Drone Detection

Standalone drone detection and visual tracking module using YOLOv8s (with SAHI on GPU) and OC-SORT.
Accepts video files, webcams, or live network streams and outputs bounding boxes, track IDs, and confidence scores per frame.

## 1. Quick Start

```bash
cd "<path-to-repo>/Drone Detection"
.venv/bin/python run_detect.py samples/v9_gazebo_1.mp4 --compute gpu --quiet --csv outputs/results.csv
```

Note: The sample video contains a pre-rendered HUD overlay, which can trigger false detections on the top-left text. Use it only as a smoke test, not for accuracy evaluation.

## 2. Supported Video Sources

| Source | Example |
|---|---|
| Video file (processes every frame) | `run_detect.py path/to/video.mp4` |
| Webcam | `run_detect.py 0 --show` |
| RTSP / HTTP stream | `run_detect.py rtsp://192.168.1.10:8554/cam --show` |
| RTP/H.264 over UDP (Gazebo camera) | `run_detect.py udp:5600 --show` |
| Custom GStreamer pipeline | `run_detect.py "gst:... ! appsink"` |

For live sources, only the latest frame is processed and older queued frames are dropped.
Only one consumer can bind to a UDP port at a time (do not read `udp:5600` while another application is already consuming that port).

## 3. Common Options

- `--compute gpu|cpu`: `gpu` (default) uses CUDA + FP16 half precision + SAHI. `cpu` runs full-frame YOLO only, which detects drones only at close range (~15 m).
- `--csv file.csv`: Write one row per processed frame (`frame,t_s,state,track_id,conf,x1,y1,x2,y2,cx,cy,pipeline_ms`).
- `--video-out file.mp4`: Save annotated output video. `--raw-out file.mp4`: Save unannotated frames (useful for recording clean test videos).
- `--show`: Display preview window (press `q` to quit). `--quiet`: Print only state changes and final summary.
- `--max-seconds N`, `--max-frames N`, `--stream-timeout N` (live mode: stop after `N` seconds with no new frame).
- `--asso-func centroid|iou|...`: OC-SORT association metric (default: `centroid`).
- `--tracker-arg=--confirm_hits=3`: Pass additional flags to `DuckTracker` (repeatable).

## 4. Python API

```python
import sys
sys.path.insert(0, "<path-to-repo>/Drone Detection")
from drone_detection import DetectorConfig, DroneTracker

trk = DroneTracker(DetectorConfig(compute="gpu"), fps=20)
det = trk.step(frame_bgr, t_seconds)  # det.state, det.track_id, det.conf, det.bbox, det.center
```

For live streams, use `LiveDroneTracker(cfg, fps, (W, H)).start()`, call `.submit(frame)`, and read the most recent result with `.latest()`.

## 5. Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
