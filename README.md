# Drone Chase — Target Tracking, SOCP Trajectory Planning & Visual Pursuit

Autonomous drone interception and visual-following stack integrating EKF target tracking, convex (SOCP) trajectory planning, YOLOv8 + OC-SORT visual detection, a PySide6 2D/3D GUI, and closed-loop Gazebo Harmonic + ArduCopter SITL + ROS 2 Humble simulation.

## Architecture

```text
core/                 Pure-Python EKF (CV/CA/CTRV/IMM), predictor, SOCP planner, mission & visual-follow logic
gui/                  PySide6 + matplotlib 2D/3D interface, internal simulator, live ROS 2 / Gazebo launcher
sim/                  Target trajectory simulator, ISAC link model, Gazebo worlds, vehicle/target SDF generators & C++ plugins
ros2_nodes/           ROS 2 Humble nodes (scenario, chase planner, vehicle interface via MAVROS, detector)
user_behaviors/       Custom post-approach behaviors (default terminal intercept: pn_interceptv3.py; template: simple_follow.py)
last_phase_guidance/  Visual PNG terminal guidance library (tail_chase.py, interceptor_guidance/)
Drone Detection/      YOLOv8s + SAHI + OC-SORT visual detector module and trained weights (weights/best.pt)
configs/              Origin, tracker, ISAC link, and scenario YAML definitions
scripts/              Official launchers (run_gui.sh, run_all.sh) and Gazebo/SITL/ROS setup helpers (sim_setup/)
```

## System Requirements

- **OS:** Ubuntu 22.04 LTS (Python 3.10)
- **ROS 2:** Humble (`ros-humble-desktop`, `mavros`, `ros_gz_bridge`, `cv_bridge`)
- **Simulator:** Gazebo Harmonic (`gz-sim8`), ArduPilot SITL (`~/ardupilot`), and `ardupilot_gazebo` plugin
- **Optimization Solver:** `clarabel` (open-source, installed by default) or optional commercial **MOSEK** (place academic license at `~/mosek/mosek.lic` for faster SOCP solves)
- **GPU (optional, recommended for detector):** NVIDIA CUDA GPU for YOLOv8 + SAHI

System packages for Gazebo/ROS simulation can be installed via `sudo bash scripts/sim_setup/install_system_deps.sh`.

## Setup

### 1. Main Virtual Environment (`.venv`)

Create the root virtual environment with `--system-site-packages` so ROS 2 Python packages (`rclpy`, `mavros_msgs`, etc.) remain accessible:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements-gui.txt
```

*(Optional)* For MOSEK acceleration: `.venv/bin/pip install "Mosek>=10"` and place your license at `~/mosek/mosek.lic`.

### 2. Detector Virtual Environment (`Drone Detection/.venv`)

Create a separate virtual environment for the YOLO + OC-SORT detector (also with `--system-site-packages` to preserve ROS 2 `cv_bridge` and system OpenCV/GStreamer):

```bash
python3.10 -m venv --system-site-packages "Drone Detection/.venv"
"Drone Detection/.venv/bin/pip" install -U pip
# Install CUDA-enabled PyTorch matching your GPU driver first if using --compute gpu
"Drone Detection/.venv/bin/pip" install -r "Drone Detection/requirements.txt"
# If pip installed a wheel that conflicts with system cv_bridge/GStreamer:
# "Drone Detection/.venv/bin/pip" uninstall -y opencv-python opencv-python-headless
```

### 3. Build Gazebo C++ Plugins

Build the custom Gazebo plugins (`GimbalLevel`, `KsisrPropulsion`, `PropSpin`):

```bash
bash scripts/sim_setup/build_plugins.sh
```

## Running

### Internal Simulation GUI Only

```bash
bash scripts/run_gui.sh
```

### Full Simulation (GUI + Gazebo + ArduPilot SITL + ROS 2 + Detector)

```bash
bash scripts/run_all.sh
```

Common options:

```bash
bash scripts/run_all.sh --vehicle ksisr               # Use KSISR interceptor (default: iris)
bash scripts/run_all.sh --vehicle ksisr --gz-window   # Open Gazebo 3D window alongside GUI
bash scripts/run_all.sh --vehicle ksisr --auto        # Auto-start Gazebo, trigger Go, and resume at breakpoint
```

## Verification & Further Documentation

- [TESTING.md](TESTING.md) — Test suite commands and troubleshooting
- [gui/README.md](gui/README.md) — GUI options, mission phases, and Gazebo/SITL integration
- [ros2_nodes/README.md](ros2_nodes/README.md) — ROS 2 topic/service graph and node details
- [Drone Detection/README.md](Drone%20Detection/README.md) — Standalone detector CLI and Python API
- [docs/BEHAVIOR_GUIDE.md](docs/BEHAVIOR_GUIDE.md) & [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — Writing custom behaviors and coordinate conventions
- [algorithm_eng.tex](algorithm_eng.tex) — Mathematical formulation
