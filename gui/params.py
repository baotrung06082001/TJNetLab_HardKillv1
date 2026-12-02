from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Tuple

from core.ekf import TrackerConfig
from core.models import CTRVParams, CVParams
from core.optics import fov_from_ff_focal
from core.planner_api import PlannerParams, auto_cam_tilt_deg


# Drone dynamics parameters changed by presets (offsets, camera, horizon, and delays stay unchanged)
DYNAMIC_KEYS: Tuple[str, ...] = (
    "v_max_mps", "a_max_mps2", "vz_up_max_mps", "vz_dn_max_mps", "az_up_max_mps2", "az_dn_max_mps2", "j_max_mps3",
    "tilt_max_deg", "drag_per_m", "drag_lin_per_s", "thrust_acc_max_mps2", "yaw_rate_max_dps", "plan_margin", "cruise_throttle", "time_margin_s",
    "capture_vel_tol_mps", "n_scp", "n_app")
FPV_REF_TARGET_MPS = 20.0          # Default FPV preset reference speed: v_max = 2.5 * 20 = 50 m/s


def planner_preset(name: str, base: PlannerParams, target_speed_mps: float = FPV_REF_TARGET_MPS) -> PlannerParams:
    """Return base with dynamics replaced by the 'fpv' or 'standard' preset."""
    if name == "fpv":
        ref = PlannerParams.fpv(max(float(target_speed_mps), 10.0))
    elif name == "standard":
        ref = PlannerParams()
    else:
        raise ValueError(f"unknown preset: {name!r}")
    out = replace(base, **{k: getattr(ref, k) for k in DYNAMIC_KEYS})
    if name == "fpv":            # Prioritize fast intercept with minimal time margin
        out = replace(out, plan_margin=1.0, cruise_throttle=0.95, time_margin_s=0.1)   # 100% peak throttle, 95% cruise throttle
    return out


# Default GUI planner overrides: follow 30 m behind at same altitude, level camera, 40 m/s max speed, 5.5 m/s^2 max accel
GUI_PLANNER_DEFAULTS = dict(offset_dx_m=-30.0, offset_h_m=0.0, min_clear_over_car_m=0.0, v_max_mps=40.0, a_max_mps2=5.5,
                            cam_tilt_deg=0.0)


def _gui_planner_params() -> PlannerParams:
    """Build default GUI PlannerParams (ideal drone with zero delay, FPV dynamics, and GUI defaults)."""
    return replace(planner_preset("fpv", PlannerParams(tau_link_s=0.0, tau_dyn_s=0.0)), **GUI_PLANNER_DEFAULTS)


@dataclass(frozen=True)
class DroneStart:
    e_m: float = 5.0
    n_m: float = 5.0
    u_m: float = 5.0           # Relative to Origin altitude (ENU Up)


@dataclass(frozen=True)
class TargetStart:
    """Simulated target start pose (WGS84 GPS or ENU) and speed cap.

    With override_start=False, the scenario file's start position is kept.
    v_max_mps caps simulated target speed and bounds predictor uncertainty growth.
    """

    override_start: bool = True        # Default: start at ENU (1200, 0, 100) m, heading 180 deg, max speed 14 m/s
    start_frame: str = "enu"           # "gps" (lat/lon/alt) or "enu" (E/N/U m relative to Origin)
    lat_deg: float = float("nan")      # NaN falls back to Origin when override is enabled
    lon_deg: float = float("nan")
    alt_amsl_m: float = float("nan")
    e_m: float = 1200.0                # NaN falls back to 0 (Origin) in ENU mode
    n_m: float = 0.0
    u_m: float = 100.0
    psi_deg: float = 180.0             # ENU heading: 0 = East, 90 = North (CCW); 180 deg moves West toward Origin
    v_max_mps: float = 14.0
    speed_from_scenario: bool = False  # If True, reset v_max to scenario design speed on load; if False, keep user v_max

    def __post_init__(self) -> None:
        if self.start_frame not in ("gps", "enu"):
            raise ValueError("start_frame ∈ {'gps', 'enu'}")


CAMERA_SENSOR_PX = (1440, 1080)     # Fixed camera sensor resolution matching sim/gazebo_model.CAMERA_WIDTH/HEIGHT


def apply_cam_focal(settings: "GuiSettings") -> "GuiSettings":
    """Update planner.fov_h_deg and fov_v_deg from cam_focal_ff_mm (diagonal full-frame equivalence)."""
    h, v = (round(x, 2) for x in fov_from_ff_focal(settings.cam_focal_ff_mm, *CAMERA_SENSOR_PX))
    if (h, v) == (settings.planner.fov_h_deg, settings.planner.fov_v_deg):
        return settings
    return replace(settings, planner=replace(settings.planner, fov_h_deg=h, fov_v_deg=v))


def apply_auto_cam(settings: "GuiSettings") -> "GuiSettings":
    """Recompute planner.cam_tilt_deg from target speed and drone drag when auto_cam_tilt is enabled."""
    if not settings.auto_cam_tilt:
        return settings
    g = auto_cam_tilt_deg(settings.target.v_max_mps, settings.planner)
    if g == settings.planner.cam_tilt_deg:
        return settings
    return replace(settings, planner=replace(settings.planner, cam_tilt_deg=g))


@dataclass(frozen=True)
class GuiSettings:
    tracker: TrackerConfig
    bias_sigma_pos_m: float = 0.5        # Predictor bias floor added to output position sigma
    bias_sigma_vel_mps: float = 0.1
    target: TargetStart = field(default_factory=TargetStart)
    planner: PlannerParams = field(default_factory=_gui_planner_params)
    drone: DroneStart = field(default_factory=DroneStart)
    predict_rate_hz: float = 10.0        # Re-prediction rate for the 120-row table (sim time)
    plan_rate_hz: float = 1.5            # Receding-horizon planning rate
    sim_duration_s: float = 120.0        # 0 = source duration; > 0 sets end time to t0 + duration (extending short scenarios)
    closed_loop: bool = False            # False = open-loop (freeze 60 s prediction at Let's go); True = keep updating EKF
    follow_a_max_mps2: float = 3.0       # Max horizontal accel during follow/zoom phase to limit camera tilt
    lock_approach: bool = True           # Open-loop: lock the approach trajectory until rendezvous (core/mission.ApproachLock)
    auto_cam_tilt: bool = True           # Auto-compute camera pitch from target speed, offset, and drag (off on manual edit)
    # Full-frame equivalent focal length [mm] (35 mm -> 52.6 deg x 40.7 deg FOV on 1440x1080 sensor)
    cam_focal_ff_mm: float = 35.0
    stop_at_arrival: bool = True         # Auto-pause at the follow point breakpoint before starting after_approach
    after_approach: str = "follow"       # Post-approach behavior (core/behavior.py): "follow" | "last_phase"

    @classmethod
    def default(cls, root: Path) -> "GuiSettings":
        return apply_auto_cam(apply_cam_focal(cls(tracker=gui_tracker_config(root))))


def gui_tracker_config(root: Path) -> TrackerConfig:
    """Load default tracker config and force automatic motion model selection (CV/CA/CTRV)."""
    return replace(TrackerConfig.from_yaml(root / "configs" / "tracker_default.yaml"), model="auto")


# --- Dotted path access ---
def _pred_default(parent: Any, head: str) -> Any:
    """Materialize pred_ctrv/pred_cv from filter parameters when unset (None)."""
    base = getattr(parent, head[len("pred_"):])
    return replace(base) if isinstance(base, (CTRVParams, CVParams)) else base


def get_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        nxt = getattr(obj, part)
        if nxt is None and part.startswith("pred_"):
            nxt = _pred_default(obj, part)
        obj = nxt
    return obj


def set_path(obj: Any, path: str, value: Any) -> Any:
    head, _, rest = path.partition(".")
    if not rest:
        return replace(obj, **{head: value})
    child = getattr(obj, head)
    if child is None:
        child = _pred_default(obj, head)
    return replace(obj, **{head: set_path(child, rest, value)})


# --- Form specifications ---
@dataclass(frozen=True)
class ParamSpec:
    path: str
    label: str
    lo: float
    hi: float
    step: float
    dec: int
    group: str
    models: Optional[Tuple[str, ...]] = None     # None = always visible; tuple restricts to listed models
    tip: str = ""
    scale: float = 1.0                           # Display value = scale * stored value (e.g., -1 for negative-down pitch)


G_QF = "Q — tracking filter"
G_QP = "Q — open-loop 60 s prediction (driver intent)"
G_R = "R — BS measurement noise"
G_G = "Gating & bias floor"

G_AUTO = "Automatic model selection (CV / CA / CTRV)"

TRACKER_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec("tracker.auto.cv.sigma_a_mps2", "CV  σ_a  [m/s²]", 0.01, 20, 0.05, 2, G_QF, None,
              "keep small: CV must be 'tight' on straight roads to win the likelihood test"),
    ParamSpec("tracker.auto.ca.sigma_j_mps3", "CA  σ_j  [m/s³]", 0.05, 50, 0.1, 2, G_QF, None, "1σ of Δa after 1 s"),
    ParamSpec("tracker.auto.ctrv.sigma_a_mps2", "CTRV  σ_a  [m/s²]", 0.01, 20, 0.05, 2, G_QF, None, "1σ of longitudinal Δv after 1 s"),
    ParamSpec("tracker.auto.ctrv.sigma_alpha_rad_s2", "CTRV  σ_α  [rad/s²]", 0.001, 2, 0.005, 3, G_QF, None, "1σ of Δω after 1 s"),
    ParamSpec("tracker.auto.tau_switch_s", "mean time between switches  [s]", 0.5, 120, 0.5, 1, G_AUTO, None,
              "Markov prior: larger = model changes need more evidence"),
    ParamSpec("tracker.auto.hysteresis", "switch hysteresis  (Δμ)", 0.0, 0.9, 0.05, 2, G_AUTO, None,
              "switch only when the new model's probability exceeds the active one by this much"),
    ParamSpec("tracker.pred_cv.sigma_a_mps2", "CV  σ_a  [m/s²]", 0.05, 20, 0.1, 2, G_QP),
    ParamSpec("tracker.pred_ca.sigma_j_mps3", "CA  σ_j  [m/s³]", 0.05, 50, 0.1, 2, G_QP),
    ParamSpec("tracker.pred_ca.tau_a_s", "CA  τ_a (acceleration decay)  [s]", 0.2, 60, 0.5, 1, G_QP, None,
              "Singer model: predicted acceleration decays as e^(−t/τ) instead of growing a·t²/2"),
    ParamSpec("tracker.pred_ctrv.sigma_a_mps2", "CTRV  σ_a  [m/s²]", 0.05, 20, 0.1, 2, G_QP),
    ParamSpec("tracker.pred_ctrv.sigma_alpha_rad_s2", "CTRV  σ_α  [rad/s²]", 0.001, 2, 0.01, 3, G_QP),
    ParamSpec("tracker.pred_ctrv.sigma_start_mps2", "CTRV  σ_start  [m/s²]", 0.0, 20, 0.5, 2, G_QP, None,
              "heading uncertainty when departing from standstill"),
    ParamSpec("tracker.ekf.r_pos_scale", "× position variance", 0.05, 1000, 0.5, 2, G_R, None,
              ">1: do not fully trust the position σ reported by the BS"),
    ParamSpec("tracker.ekf.r_vel_scale", "× velocity variance", 0.05, 1000, 0.5, 2, G_R),
    ParamSpec("tracker.ekf.r_pos_floor_m", "position σ floor  [m]", 0.0, 50, 0.1, 2, G_R, None, "added in quadrature to R"),
    ParamSpec("tracker.ekf.r_vel_floor_mps", "velocity σ floor  [m/s]", 0.0, 10, 0.05, 2, G_R),
    ParamSpec("tracker.ekf.gate_prob", "gating P(χ² ≤ threshold)", 0.9, 0.999999, 0.001, 6, G_G),
    ParamSpec("bias_sigma_pos_m", "unobservable position bias  [m]", 0.0, 20, 0.1, 2, G_G, None,
              "added to the σ of the prediction table (slow bias, clock skew)"),
    ParamSpec("bias_sigma_vel_mps", "velocity bias  [m/s]", 0.0, 5, 0.05, 2, G_G),
)

G_APPROACH = "Approach to the follow point"
# Approach algorithm options for the Drone tab combo: (key, label, planner.approach_from_behind)
APPROACH_MODES: Tuple[Tuple[str, str, bool], ...] = (
    ("direct", "Direct min-time (rendezvous at the follow point)", False),
    ("behind", "From behind (turn around before the follow point)", True),
)

PLANNER_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec("planner.offset_dx_m", "dx  (ahead of target > 0)  [m]", -200, 200, 1.0, 1, "Follow offset (target FLU frame)", None,
              "dx < 0: follow behind"),
    ParamSpec("planner.offset_dy_m", "dy  (left of target > 0)  [m]", -200, 200, 1.0, 1, "Follow offset (target FLU frame)"),
    ParamSpec("planner.offset_h_m", "h  (above target, < 0 = below)  [m]", -300, 300, 1.0, 1, "Follow offset (target FLU frame)",
              None, "negative h (drone below the target, e.g. birds) also needs a negative min clearance"),
    ParamSpec("planner.min_clear_over_car_m", "min clearance above target  [m]", -300, 300, 1.0, 1,
              "Follow offset (target FLU frame)", None, "hard limit U_drone ≥ U_target + this; negative allows flying below"),
    ParamSpec("planner.safe_dist_m", "d_min (3-D distance to target)  [m]", 0.5, 200, 0.5, 1, "Follow offset (target FLU frame)",
              None, "the drone never plans closer than this to the (predicted) target; Zoom is limited by it too"),
    ParamSpec("planner.behind_window_s", "turn-around done before rendezvous  [s]", 0.0, 30.0, 0.5, 1, G_APPROACH, None,
              "'From behind' only: during this last part of the approach the drone must already be behind the target\n"
              "and flying in its direction (5 s: KSISR head-on in Gazebo braked at ~14 instead of ~35 m/s²)"),
    ParamSpec("planner.v_max_mps", "v_max (horizontal)  [m/s]", 1, 120, 1.0, 1, "Limits & rates", None,
              "also limited by drag + tilt/thrust: see 'effective limits' below"),
    ParamSpec("planner.a_max_mps2", "a_max (horizontal)  [m/s²]", 0.5, 60, 0.5, 1, "Limits & rates", None,
              "also limited by max tilt: a_h ≤ g·tan(tilt)"),
    ParamSpec("planner.horizon_s", "planning horizon  [s]", 5, 30, 1.0, 0, "Limits & rates", None, "first 10–20 s of the prediction"),
    ParamSpec("planner.tilt_max_deg", "max tilt (pitch/roll)  [°]", 5, 79, 1.0, 0, "Limits & rates", None, "caps horizontal acceleration: |a_h| ≤ (g + a_z)·tan(tilt)"),
    ParamSpec("planner.j_max_mps3", "jerk max  [m/s³]", 1, 300, 1.0, 1, "Limits & rates"),
    ParamSpec("planner.vz_up_max_mps", "climb rate max  [m/s]", 0.5, 40, 0.5, 1, "Limits & rates"),
    ParamSpec("planner.vz_dn_max_mps", "descent rate max  [m/s]", 0.5, 40, 0.5, 1, "Limits & rates"),
    ParamSpec("planner.yaw_rate_max_dps", "yaw rate max  [°/s]", 10, 1000, 10, 0, "Limits & rates"),
    ParamSpec("planner.drag_per_m", "drag coefficient c_d  [1/m]", 0.0, 0.05, 0.0005, 4, "Airframe (sets the top speed)", None,
              "a_drag = (c_lin + c_d·|v|)·v; top speed ≈ √(g·tan(tilt)/c_d) when c_lin = 0. 0 = no drag (unrealistic)"),
    ParamSpec("planner.drag_lin_per_s", "linear drag c_lin  [1/s]", 0.0, 1.0, 0.002, 4, "Airframe (sets the top speed)", None,
              "linear part of a_drag = (c_lin + c_d·|v|)·v (rotor H-force ∝ ω·v). 0 = quadratic drag only"),
    ParamSpec("planner.thrust_acc_max_mps2", "thrust-to-weight ratio  (0 = unlimited)", 0.0, 15, 0.1, 2,
              "Airframe (sets the top speed)", None, "max thrust / weight; must be > 1. Racing quads: 4–8, camera quads: 2–3",
              scale=1.0 / 9.80665),
    ParamSpec("planner.cruise_throttle", "cruise throttle  [% of top speed]", 20, 100, 1, 0, "Airframe (sets the top speed)", None,
              "cruise speed = this × top speed (top speed = min(v_max, drag-limited speed)); v_max is a separate hard cap",
              scale=100.0),
    ParamSpec("planner.plan_margin", "peak throttle  [% of accel/tilt/thrust/jerk]", 20, 100, 1, 0, "Airframe (sets the top speed)",
              None, "share of the acceleration, tilt, thrust, jerk and climb limits used when accelerating, braking or turning",
              scale=100.0),
    ParamSpec("planner.tau_link_s", "τ link (residual)  [s]", 0.0, 2.0, 0.05, 2, "Delay compensation", None, "target is evaluated at t + τ; EKF already compensates measurement delay"),
    ParamSpec("planner.tau_dyn_s", "τ drone dynamics  [s]", 0.0, 2.0, 0.05, 2, "Delay compensation", None, "0 for the ideal simulated drone"),
    ParamSpec("planner.cam_tilt_deg", "camera pitch  (− = down)  [°]", -90, 90, 1.0, 1, "Camera", None,
              "optical axis vs. the HORIZON with the gimbal on (0 = level: the + of the camera view sits on the horizon),\n"
              "vs. the body x axis with a fixed camera; negative = pointing down (stored as cam_tilt_deg = −pitch)", scale=-1.0),
    ParamSpec("cam_focal_ff_mm", "focal length (full-frame equiv.)  [mm]", 8, 400, 5.0, 1, "Camera", None,
              "35 mm-equivalent focal length (diagonal match, 1440×1080 sensor). Sets both FOVs below.\n"
              "35 mm ≈ 53°×41°, 50 mm ≈ 38°×29°, 85 mm ≈ 23°×17°, 135 mm ≈ 15°×11° (horizontal × vertical)"),
    ParamSpec("planner.fov_h_deg", "FOV horizontal  [°]", 1, 160, 1.0, 1, "Camera", None,
              "computed from the focal length (read-only)"),
    ParamSpec("planner.fov_v_deg", "FOV vertical  [°]", 1, 160, 1.0, 1, "Camera", None,
              "computed from the focal length (read-only)"),
    ParamSpec("planner.fov_sigma_k", "keep k·σ ellipse in frame  (k)", 0.0, 4.0, 0.25, 2, "Camera"),
    ParamSpec("plan_rate_hz", "planning rate  [Hz]", 0.2, 5, 0.25, 2, "Limits & rates"),
    ParamSpec("follow_a_max_mps2", "a_max while following / zooming  [m/s²]", 0.5, 30, 0.5, 1, "Limits & rates", None,
              "after the first rendezvous (Gazebo): gentle horizontal acceleration so the fixed camera tilts little"),
    ParamSpec("predict_rate_hz", "prediction rate  [Hz]", 1, 30, 1.0, 0, "Limits & rates"),
    ParamSpec("drone.e_m", "E  [m]", -5000, 5000, 5.0, 1, "Drone start position (ENU; moves the drone until Let's go)"),
    ParamSpec("drone.n_m", "N  [m]", -5000, 5000, 5.0, 1, "Drone start position (ENU; moves the drone until Let's go)"),
    ParamSpec("drone.u_m", "U  [m]", -500, 3000, 1.0, 1, "Drone start position (ENU; moves the drone until Let's go)"),
)

MODEL_LABELS = {"cv": "CV  [pE, pN, vE, vN]", "ca": "CA  [pE, pN, vE, vN, aE, aN]", "ctrv": "CTRV  [pE, pN, v, ψ, ω]"}
