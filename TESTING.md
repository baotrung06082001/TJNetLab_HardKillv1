# Installation and Testing Guide (`drone_chase`)

Development environment: Linux, Python 3.13, numpy 2.5, scipy 1.18, cvxpy 1.9, clarabel 0.11, pyproj 3.8, PySide6 6.12.
Minimum versions in `requirements*.txt` are estimated and not verified on Python 3.10 / Ubuntu 22.04; use Python 3.11+ if issues occur.

## 0. Installation (One-time)

```bash
unzip drone_chase_planner.zip && cd drone_chase
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt            # core + planner (no GUI)
# optional, for GUI: pip install -r requirements-gui.txt
```
Run all commands below from `drone_chase/` with `PYTHONPATH=.` (`pytest` adds this automatically via `pytest.ini`).

## 1. Quick Check (~5 s): Planner

```bash
python -m pytest -q tests/test_planner.py
```
Expected: `21 passed`. Covers exact target-state capture; velocity/acceleration/jerk/tilt bounds and exact sampling; determinism; delay `τ` shifting the target by `v·τ`;
target faster than `v_max` and out of reach -> `pursuit`; initial state outside bounds / inside safety sphere; NaN heading `ψ`; stationary target; FOV constraints; uncertainty weighting;
solver failure -> braking fallback; solve time; **FPV drone** (thrust-limited bounds, active thrust constraint, 1 km pursuit without exceeding `v_max`, head-on approach preserving safety margin).

## 2. Full Test Suite

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q          # offscreen: run GUI tests headless
```
Includes core EKF/predictor/planner, ROS pure-Python helpers, simulation, and GUI tests. Without PySide6 (`requirements.txt` only), GUI test files auto-skip.

## 3. Submodule Test Suites

```bash
python -m pytest -q last_phase_guidance/tests
"Drone Detection/.venv/bin/python" -m unittest discover -s "Drone Detection/tests" -v
```

## 4. GUI (Requires `requirements-gui.txt`)

```bash
python -m gui --dataset data/aircraft_meta.json      # or data/bird_meta.json (3D)
```
The SOCP planner is used automatically when `cvxpy` is installed; otherwise the GUI falls back to the stub planner. The internal GUI assumes an ideal drone (`τ = 0`).

## 5. Troubleshooting

- `ModuleNotFoundError: No module named 'pyproj' / 'cvxpy'` -> run `pip install -r requirements.txt` inside the active venv.
- Frequent `SolverError` or `status=fallback_brake` -> inspect `plan.info`; a zero-drag retry runs before braking. Report alongside input state (`DroneState`, `prm`).
- GUI tests hang or fail with `xcb` error -> set `QT_QPA_PLATFORM=offscreen`.
- Metrics deviate significantly from the table -> check `cvxpy`/`clarabel` versions (`pip list | grep -iE "cvxpy|clarabel"`).
