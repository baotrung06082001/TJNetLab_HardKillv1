from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.io_schema import PredictionTable
from core.planner_api import PlanTable
from core.predictor import ENUPrediction

ERR_HORIZONS_S: Tuple[float, ...] = (5.0, 10.0, 30.0, 60.0)


@dataclass
class MeasEvent:
    t_rx_s: float
    t_meas_s: float
    delay_s: float
    e_m: float
    n_m: float
    status: str
    nis: float
    oosm: bool


@dataclass
class FrameSnapshot:
    t_now_s: float = 0.0
    t0_s: float = 0.0
    t1_s: Optional[float] = None
    source_name: str = ""
    has_truth: bool = False
    tracking: bool = False
    finished: bool = False
    arrived: bool = False                          # Paused at the follow point breakpoint (resumable)
    t_hover_s: float = math.nan                    # Timestamp of entering hover phase (NaN if not entered)

    # --- Target ---
    # All position arrays have 3 columns [E, N, U] relative to Origin; 2D uses first two, 3D uses all three.
    truth_path: Optional[np.ndarray] = None        # (n, 3) path traveled up to t_now
    truth_now: Optional[np.ndarray] = None         # (3,)
    truth_future: Optional[np.ndarray] = None      # (m, 3) next 60 s for ground-truth comparison
    track_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # EKF estimate history
    est_pos: Optional[np.ndarray] = None           # (3,) [E, N, U]
    est_vel: Optional[np.ndarray] = None           # (3,)
    est_psi: float = math.nan
    est_sigma_pos: Optional[np.ndarray] = None     # (2,) current sigma_E, sigma_N
    meas_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))      # Accepted measurements (U = NaN if altitude missing)
    gated_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))     # Rejected (gated) measurements
    pred: Optional[ENUPrediction] = None
    err_pairs: Optional[np.ndarray] = None         # (k, 2, 3): [predicted, truth] pairs at comparison horizons
    err_by_h: Dict[float, float] = field(default_factory=dict)        # Horizontal errors [m]
    err_up_by_h: Dict[float, float] = field(default_factory=dict)     # Signed vertical errors (predicted - truth) [m]
    est_err_now_m: float = math.nan
    est_err_up_now_m: float = math.nan

    # --- Drone ---
    drone_pos: Optional[np.ndarray] = None         # (3,)
    drone_vel: Optional[np.ndarray] = None
    drone_yaw: float = 0.0
    drone_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    plan: Optional[PlanTable] = None
    plan_error: str = ""

    # --- Tables and diagnostics ---
    table: Optional[PredictionTable] = None
    pred_version: int = 0
    plan_version: int = 0
    log_version: int = 0
    recent_events: List[MeasEvent] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    last_status: str = ""

    # --- Mission (core/mission.py) ---
    phase: str = "tracking"                        # tracking | go | hover
    closed_loop: bool = False                      # True = EKF keeps updating after Let's go; False = frozen prediction
    t_go_s: float = math.nan
    t_end_s: float = math.nan                      # End time of the 60 s frozen prediction table
    d_true_now_m: float = math.nan                 # Drone-to-true-target distance after Let's go (when truth is present)
    d_true_min_m: float = math.nan
    in_fov_now: Optional[bool] = None              # Whether the true target is inside the camera FOV
    fov_fraction: float = math.nan                 # Fraction of time in FOV since Let's go
    n_ignored: int = 0                             # Measurements ignored after Let's go
    meas_pos: Optional[np.ndarray] = None          # (3,) latest raw ISAC measurement in ENU (U = NaN if altitude missing)
    meas_vel: Optional[np.ndarray] = None          # (3,)
    truth_vel_now: Optional[np.ndarray] = None     # (3,) current true velocity (when truth is present)
    base_enu: Optional[np.ndarray] = None          # (3,) reference Base position (ISAC station or ENU origin)
    base_name: str = "ENU origin"
    t_arrive_pred_s: float = math.nan              # Elapsed s from Let's go to predicted follow-point arrival
    t_arrive_true_s: float = math.nan              # Elapsed s from Let's go to ground-truth follow-point arrival
    d_follow_pred_m: float = math.nan              # Current distance to follow point [m]
    d_follow_true_m: float = math.nan

    # --- Automatic motion model ---
    active_model: str = ""
    model_probs: Dict[str, float] = field(default_factory=dict)

    # --- Plan display clipping ("Draw uncertainty up to") ---
    plan_t_end_s: float = math.inf                 # Only draw plan rows with t <= plan_t_end_s
    plan_ext: Optional[np.ndarray] = None          # (m, 3) dashed follow-reference extension beyond the plan horizon


def mission_state(s: FrameSnapshot) -> str:
    """Map snapshot to UI state key (gui/theme.STATES): tracking | flying | arrived | hover."""
    if s.phase == "tracking":
        return "tracking"
    if s.phase == "hover":
        return "hover"
    return "arrived" if math.isfinite(s.t_arrive_pred_s) else "flying"


def phase_segments(s: FrameSnapshot) -> List[Tuple[float, float, str]]:
    """Return elapsed phase intervals [(t_start, t_end, state)] from t0 up to t_now [s]."""
    now = s.t_now_s
    marks = [(s.t0_s, "tracking")]
    if math.isfinite(s.t_go_s):
        marks.append((s.t_go_s, "flying"))
        if math.isfinite(s.t_arrive_pred_s):
            marks.append((s.t_go_s + s.t_arrive_pred_s, "arrived"))
    if math.isfinite(s.t_hover_s):
        marks.append((s.t_hover_s, "hover"))
    marks = sorted((min(t, now), k) for t, k in marks)
    out = []
    for i, (t, k) in enumerate(marks):
        t_end = marks[i + 1][0] if i + 1 < len(marks) else now
        if t_end > t + 1e-9 or (i + 1 == len(marks) and t_end >= t):
            out.append((t, t_end, k))
    return out


def mission_lines(s: FrameSnapshot) -> List[str]:
    """Format shared mission status lines for 2D and 3D HUDs."""
    if s.phase == "tracking":
        return ["READY: drone waiting at start — press “Let's go”" if s.tracking else "waiting for EKF to initialise…"]
    t_go = s.t_now_s - s.t_go_s
    head = ((f"GO +{t_go:5.1f} s: closed loop, EKF keeps tracking, following the latest prediction" if s.closed_loop else
             (f"GO +{t_go:5.1f} s: EKF frozen, following prediction (table ends +{s.t_end_s - s.t_go_s:.0f} s)"
              if not s.t_now_s >= s.t_end_s else
              f"GO +{t_go:5.1f} s: 60 s table used up -> following extrapolation + camera")) if s.phase == "go"
            else f"HOVER (+{t_go:.1f} s since Let's go)")
    if s.phase == "go" and s.arrived:
        head = f"ARRIVED at follow point +{s.t_arrive_pred_s:.2f} s after Let's go (stopped; Resume)"
    out = [head]
    if np.isfinite(s.d_true_now_m):
        fov = "—" if s.in_fov_now is None else ("YES" if s.in_fov_now else "no")
        frac = "" if not np.isfinite(s.fov_fraction) else f" ({100 * s.fov_fraction:.0f}% of time)"
        out.append(f"TRUE target: dist {s.d_true_now_m:6.1f} m (min {s.d_true_min_m:.1f})   in frame: {fov}{frac}")
    return out


def plan_visible(s: FrameSnapshot):
    """Return (P (n, 3), phase (n,)) clipped to plan_t_end_s (min 2 rows), or (None, None)."""
    p = s.plan
    if p is None:
        return None, None
    n = max(int(np.searchsorted(p.t_s, s.plan_t_end_s, side="right")), 2)
    return p.p_enu[:n], p.phase[:n]


def drone_speed_line(s: FrameSnapshot) -> Optional[str]:
    """Format current 3D, horizontal, and vertical drone speed."""
    if s.drone_vel is None:
        return None
    v = np.asarray(s.drone_vel, float)
    vh, vz = float(np.hypot(v[0], v[1])), float(v[2])
    sp = float(np.linalg.norm(v))
    return f"drone speed = {sp:5.2f} m/s ({3.6 * sp:5.1f} km/h)   horiz {vh:5.2f}   vert {vz:+5.2f} m/s"


def dashboard_values(s: FrameSnapshot) -> dict:
    """Compute dashboard metrics: flight_s, 2D horizontal dist_m to Base, and target speed_mps.

    Before Let's go, target metrics use the latest raw ISAC measurement; afterward they use ground truth if available.
    """
    def norm(v):
        if v is None or not np.all(np.isfinite(v[:2])):
            return math.nan
        return float(np.linalg.norm(v if np.isfinite(v[2]) else v[:2]))
    flying = s.phase != "tracking"
    if flying:
        pos, vel, src = s.truth_now, s.truth_vel_now, "truth"
    else:
        pos, vel, src = s.meas_pos, s.meas_vel, "isac"
    base = s.base_enu if s.base_enu is not None else np.zeros(3)
    rel = None if pos is None else np.asarray(pos, float) - base
    return dict(flight_s=(s.t_now_s - s.t_go_s) if flying and np.isfinite(s.t_go_s) else math.nan,
                dist_m=float(np.hypot(*rel[:2])) if rel is not None and np.all(np.isfinite(rel[:2])) else math.nan,
                speed_mps=norm(vel), source=src, flying=flying, base_name=s.base_name,
                t_arrive_pred=s.t_arrive_pred_s, t_arrive_true=s.t_arrive_true_s,
                d_follow_pred=s.d_follow_pred_m, d_follow_true=s.d_follow_true_m)
