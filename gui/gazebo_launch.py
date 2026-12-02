from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from core.ekf import TrackerConfig
from core.geo import GeoFrame
from core.planner_api import PlannerParams, auto_cam_tilt_deg, steady_follow_pitch_deg

from .params import DYNAMIC_KEYS, GuiSettings

SITL_V_MAX_MPS = 25.0            # iris: sim/gazebo/chase_sitl.parm WPNAV_SPEED 2500
SITL_TILT_MAX_DEG = 35.0         # iris: ANGLE_MAX 3500
VEHICLE_LIMITS = {"iris": (SITL_V_MAX_MPS, SITL_TILT_MAX_DEG),
                  "ksisr": (47.5, 78.0)}   # KSISR limits measured via scripts/sim_setup/vehicle_check.py (sim/gazebo_vehicle.MEASURED)
VEHICLES = tuple(VEHICLE_LIMITS)
MAX_HOLD_DIST_M = 200.0          # vehicle_interface_node max_hold_dist_m
GZ_GROUND_HALF_M = 2900.0        # Half-extent of the 6000x6000 m chase.sdf ground plane around Origin
GZ_MIN_U_M = 3.0                 # Ground plane in chase.sdf is at U = 0; enforce U >= 3 m geofence
GZ_TAU_DYN_S = 0.0               # Additional SITL setpoint lag beyond tau_link (measured ~0 with accel feedforward)
GZ_MIN_CLEAR_OVER_CAR_M = 3.0    # Minimum clearance above ground targets to prevent ground impact
GZ_GROUND_CAR_U_M = 10.0         # Targets starting below this ENU altitude are treated as ground targets


@dataclass(frozen=True)
class GazeboOptions:
    show_gazebo: bool = False            # Show Gazebo GUI window; False runs headless while still rendering camera
    rviz: bool = False
    sitl_safe_dynamics: bool = True
    vehicle: str = "iris"                # "iris" | "ksisr"
    detect: str = "gpu"                  # detector_node device: "gpu" | "cpu" | "" (disabled)
    target: str = "iris"                 # Gazebo target model (sim/gazebo_targets.TARGETS): iris | vtol | plane | wing | car
    log_dir: Path = Path("/tmp/drone_chase_gui_sim")


@dataclass
class LaunchPlan:
    argv: List[str]
    env: Dict[str, str]
    log_dir: Path
    planner: PlannerParams
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def vehicle_dynamics(vehicle: str) -> Dict[str, object]:
    """Return planner dynamics matching the measured Gazebo SITL vehicle."""
    if vehicle == "iris":
        base = PlannerParams()
        return {k: getattr(base, k) for k in DYNAMIC_KEYS}
    if vehicle == "ksisr":
        from sim.gazebo_vehicle import design, planner_dynamics
        base = PlannerParams()
        out = {k: getattr(base, k) for k in DYNAMIC_KEYS}
        out.update(planner_dynamics(design()))
        return out
    raise ValueError(f"vehicle must be in {VEHICLES}, got {vehicle!r}")


def gazebo_planner_params(gui_prm: PlannerParams, sitl_safe: bool, vehicle: str = "iris",
                          car_u_m: Optional[float] = None) -> PlannerParams:
    """Adapt GUI planner parameters for Gazebo SITL; car_u_m=None treats the target as ground-based."""
    base = PlannerParams()
    out = replace(gui_prm, tau_link_s=base.tau_link_s, tau_dyn_s=GZ_TAU_DYN_S, u_min_m=max(gui_prm.u_min_m, GZ_MIN_U_M))
    if car_u_m is None or not math.isfinite(car_u_m) or car_u_m < GZ_GROUND_CAR_U_M:
        cu = 0.0 if car_u_m is None or not math.isfinite(car_u_m) else car_u_m
        h = max(gui_prm.offset_h_m, GZ_MIN_CLEAR_OVER_CAR_M, GZ_MIN_U_M - cu)
        out = replace(out, offset_h_m=h, min_clear_over_car_m=max(gui_prm.min_clear_over_car_m, GZ_MIN_CLEAR_OVER_CAR_M))
    if sitl_safe:
        out = replace(out, **vehicle_dynamics(vehicle))
    return out


def ros_value(v) -> str:
    """Format a value for ROS `-p name:=value` (YAML), keeping a decimal point for floats."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return ".nan"
        if math.isinf(v):
            return ".inf" if v > 0 else "-.inf"
        r = repr(float(v))
        return r if any(c in r for c in ".e") else r + ".0"
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(ros_value(float(x) if isinstance(x, int) and not isinstance(x, bool) else x) for x in v) + "]"
    return str(v)


def planner_overrides(prm: PlannerParams) -> Dict[str, object]:
    """Return PlannerParams fields that differ from the default 'standard' preset."""
    base = PlannerParams()
    return {f.name: getattr(prm, f.name) for f in fields(PlannerParams) if getattr(prm, f.name) != getattr(base, f.name)}


def tracker_to_dict(cfg: TrackerConfig) -> dict:
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    return clean(asdict(cfg))


def write_tracker_yaml(cfg: TrackerConfig, path: Path) -> Path:
    import yaml
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# generated by GUI (gui/gazebo_launch.py) -- active Q/R configuration\n"
                    + yaml.safe_dump(tracker_to_dict(cfg), sort_keys=False), encoding="utf-8")
    return path


def check_origin(root: Path, frame: GeoFrame, tol_deg: float = 1e-7, tol_m: float = 0.01) -> None:
    """Verify the GUI Origin matches configs/origin.json used by the Gazebo world and SITL home."""
    f = GeoFrame.from_json(Path(root) / "configs" / "origin.json").origin
    o = frame.origin
    if abs(o.lat_deg - f.lat_deg) > tol_deg or abs(o.lon_deg - f.lon_deg) > tol_deg or abs(o.alt_m - f.alt_m) > tol_m:
        raise ValueError(f"GUI Origin ({o.lat_deg:.7f}, {o.lon_deg:.7f}, {o.alt_m:.2f}) differs from configs/origin.json "
                         f"({f.lat_deg:.7f}, {f.lon_deg:.7f}, {f.alt_m:.2f}) used by Gazebo world and SITL home. "
                         "Save Origin (Setup -> Save) or reload configs/origin.json before starting Gazebo.")


def build_launch(root: Path, settings: GuiSettings, frame: GeoFrame, scenario_path: Path, seed: int,
                 link_cfg: Path, target_start_enu: Sequence[float], opts: GazeboOptions) -> LaunchPlan:
    """Write camera model and tracker YAML into opts.log_dir and return the LaunchPlan without launching."""
    from sim.gazebo_model import write_camera_model
    root = Path(root)
    check_origin(root, frame)
    log_dir = Path(opts.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if opts.vehicle not in VEHICLES:
        raise ValueError(f"vehicle must be in {VEHICLES}, got {opts.vehicle!r}")
    car_u = float(target_start_enu[2]) if len(target_start_enu) >= 3 else None
    prm = gazebo_planner_params(settings.planner, opts.sitl_safe_dynamics, opts.vehicle, car_u)
    warn: List[str] = []
    notes: List[str] = []
    if settings.auto_cam_tilt:          # Recompute camera tilt using Gazebo drone drag and offset
        v = float(settings.target.v_max_mps)
        prm = replace(prm, cam_tilt_deg=auto_cam_tilt_deg(v, prm))
        if prm.cam_gimbal:
            notes.append(f"camera pitch auto {-prm.cam_tilt_deg:+.1f}° vs. horizon (gimbal compensates {opts.vehicle} "
                         f"nose-down {steady_follow_pitch_deg(v, prm):.1f}° at {v:g} m/s)")
        else:
            notes.append(f"camera pitch auto {-prm.cam_tilt_deg:+.1f}° ({opts.vehicle} pitched "
                         f"{steady_follow_pitch_deg(v, prm):.1f}° at {v:g} m/s)")
    v_lim, tilt_lim = VEHICLE_LIMITS[opts.vehicle]
    if prm.v_max_mps > v_lim or prm.tilt_max_deg > tilt_lim:
        warn.append(f"drone v_max {prm.v_max_mps:.0f} m/s / tilt {prm.tilt_max_deg:.0f} deg exceeds {opts.vehicle} SITL limits "
                    f"(~{v_lim:.0f} m/s, {tilt_lim:.0f} deg): drone may fall behind the plan")
    if prm.offset_h_m > settings.planner.offset_h_m:
        warn.append(f"target near the ground (U = {0.0 if car_u is None else car_u:.0f} m): Gazebo follows at h = "
                    f"{prm.offset_h_m:.0f} m above the target instead of {settings.planner.offset_h_m:.0f} m "
                    f"(ground U ≥ {GZ_MIN_U_M:.0f} m, clearance ≥ {GZ_MIN_CLEAR_OVER_CAR_M:.0f} m)")
    models = log_dir / "models"
    from sim.gazebo_model import CAMERA_HEIGHT, CAMERA_RATE_HZ, CAMERA_WIDTH, sensor_vfov_deg
    vfov = round(sensor_vfov_deg(prm.fov_h_deg), 2)          # Fixed 1440x1080 sensor: derive vertical FOV from aspect ratio
    if abs(vfov - prm.fov_v_deg) > 0.05:
        notes.append(f"camera FOV vertical {vfov:.1f}° (sensor {CAMERA_WIDTH}×{CAMERA_HEIGHT}, {prm.fov_h_deg:g}° horizontal) "
                     f"instead of {prm.fov_v_deg:.1f}°")
        prm = replace(prm, fov_v_deg=vfov)
    write_camera_model(models, prm.cam_tilt_deg, prm.fov_h_deg, prm.fov_v_deg, vehicle=opts.vehicle,
                       width=CAMERA_WIDTH, height=CAMERA_HEIGHT, rate_hz=CAMERA_RATE_HZ, gimbal=prm.cam_gimbal,
                       gimbal_min_deg=prm.gimbal_min_deg, gimbal_max_deg=prm.gimbal_max_deg)
    if prm.cam_gimbal:
        notes.append(f"1-axis pitch gimbal: optical axis held at {-prm.cam_tilt_deg:+.1f}° vs. horizon "
                     f"(joint {prm.gimbal_min_deg:g}…{prm.gimbal_max_deg:g}° vs. body; plugin GimbalLevel)")
    notes.append(f"camera {CAMERA_WIDTH}×{CAMERA_HEIGHT} @ {CAMERA_RATE_HZ:g} Hz (global shutter)")
    tracker_yaml = write_tracker_yaml(settings.tracker, log_dir / "tracker_gui.yaml")

    tg, dr = settings.target, settings.drone
    hold = (float(dr.e_m), float(dr.n_m), max(float(dr.u_m), 5.0))
    if max(abs(hold[0]), abs(hold[1])) > GZ_GROUND_HALF_M:
        raise ValueError(f"drone spawn point {hold[:2]} is outside chase world ground bounds (|E|, |N| <= {GZ_GROUND_HALF_M:.0f} m)")
    duration = settings.sim_duration_s if settings.sim_duration_s > 0 else 300.0
    scn = dict(seed=int(seed), link_config=str(link_cfg), override_start=bool(tg.override_start),
               start_enu=[float(x) for x in target_start_enu], psi_deg=float(tg.psi_deg), v_max_mps=float(tg.v_max_mps),
               duration_s=float(duration))
    chase = dict(planner_preset="standard", tracker_yaml=str(tracker_yaml), target_v_max_mps=float(tg.v_max_mps),
                 predict_rate_hz=float(settings.predict_rate_hz), plan_rate_hz=float(settings.plan_rate_hz),
                 lock_approach=bool(settings.lock_approach), follow_a_max_mps2=float(settings.follow_a_max_mps2))
    chase.update({f"planner.{k}": v for k, v in planner_overrides(prm).items()})

    argv = ["bash", str(root / "scripts" / "sim_setup" / "run_chase_sim.sh"), "--go-after", "-1", "--run-after-go", "0",
            "--scenario", str(scenario_path), "--model-dir", str(models), "--vehicle", opts.vehicle,
            "--spawn", f"{hold[0]:.2f},{hold[1]:.2f}"]          # Spawn beneath the Drone start position for vertical takeoff
    if not opts.show_gazebo:
        argv.append("--headless")
    if opts.rviz:
        argv.append("--rviz")
    if opts.detect:
        if opts.detect not in ("gpu", "cpu"):
            raise ValueError(f"detect must be in {{'gpu', 'cpu', ''}}, got {opts.detect!r}")
        argv += ["--detect", opts.detect]
        if not (root / "Drone Detection" / ".venv" / "bin" / "python").exists():
            warn.append("drone detection: 'Drone Detection/.venv' not found -> no bounding boxes")
    from sim.gazebo_targets import DRONE_LIKE, TARGETS
    if opts.target not in TARGETS:
        raise ValueError(f"target must be in {tuple(TARGETS)}, got {opts.target!r}")
    argv += ["--target", opts.target]
    notes.append(f"Gazebo target: {TARGETS[opts.target][1]}")
    if opts.target == "car" and car_u is not None and car_u >= GZ_GROUND_CAR_U_M:
        notes.append(f"the car starts at U = {car_u:.0f} m (flying): set the target start height to 0 in Setup for a road car")
    if opts.detect and opts.target not in DRONE_LIKE:
        notes.append("the detector is trained on drones: few or no boxes expected on a car")
    argv.append("--closed-loop" if settings.closed_loop else "--open-loop")
    for k, v in scn.items():
        argv += ["--scn-param", f"{k}:={ros_value(v)}"]
    argv += ["--vi-param", f"hold_enu:={ros_value(list(hold))}"]
    argv.append("--")
    for k, v in chase.items():
        argv += ["-p", f"{k}:={ros_value(v)}"]
    return LaunchPlan(argv=argv, env={"LOG_DIR": str(log_dir)}, log_dir=log_dir, planner=prm, warnings=warn, notes=notes)
