from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .geo import GeoFrame, wrap_pi, yaw_enu_to_bearing
from .predictor import ENUPrediction

PLAN_SCHEMA = "drone_chase.plan/1"
PHASE_APPROACH, PHASE_FOLLOW = 0, 1
PHASE_NAMES = {PHASE_APPROACH: "approach", PHASE_FOLLOW: "follow"}


@dataclass(frozen=True)
class PlannerParams:
    """Configurable planner parameters in ENU/SI units.

    Follow offset is expressed in the target FLU frame: [dE, dN] = R(psi) @ [dx, dy], with h > 0 above target.
    Defaults represent an uncalibrated ~1-3 kg quadcopter and should be tuned for the target vehicle.
    """

    offset_dx_m: float = -12.0     # dx < 0: follow behind the target
    offset_dy_m: float = 0.0
    offset_h_m: float = 15.0       # Height above the target
    v_max_mps: float = 20.0        # Maximum horizontal speed
    a_max_mps2: float = 4.0        # Maximum horizontal acceleration
    horizon_s: float = 15.0        # Planning horizon duration
    dt_s: float = 0.1              # PlanTable sampling step

    # Remaining point-mass kinematic and aerodynamic limits
    vz_up_max_mps: float = 4.0
    vz_dn_max_mps: float = 3.0
    az_up_max_mps2: float = 4.0    # Upward vertical acceleration limit (above g)
    az_dn_max_mps2: float = 3.0
    j_max_mps3: float = 8.0
    tilt_max_deg: float = 25.0     # Maximum thrust vector tilt angle
    drag_per_m: float = 0.005      # Quadratic drag c_d [1/m] in a_drag = (c_lin + c_d * |v|) * v
    drag_lin_per_s: float = 0.0    # Linear drag c_lin [1/s] (rotor H-force)
    thrust_acc_max_mps2: float = 0.0  # Max |thrust| / m = TWR * g [m/s^2]; 0 disables constraint
    plan_margin: float = 0.9       # Fraction of peak accel/tilt/thrust/jerk/v_z limits used for planning
    cruise_throttle: float = 0.9   # Cruise speed fraction of effective top horizontal speed
    min_clear_over_car_m: float = 4.0     # Minimum altitude clearance above target
    max_height_above_car_m: float = 120.0
    u_min_m: float = -1.0e9        # Optional absolute ENU Up floor
    u_max_m: float = 1.0e9
    safe_dist_m: float = 1.0       # Minimum 3D separation from target

    # Latency compensation: tau = tau_link + tau_dyn; target quantities are evaluated at t + tau
    tau_link_s: float = 0.05       # Uncompensated command/clock link latency
    tau_dyn_s: float = 0.25        # Drone position tracking lag relative to setpoints

    # Approach phase configuration
    approach_objective: str = "min_time"  # "min_time" | "blend" | "min_energy"
    time_weight_rel: float = 1.0        # Blend weight: lambda = rel * J(T_min) / T_min
    time_margin_s: float = 0.5          # Safety margin added to T_min in min_time mode
    time_window_s: float = 6.0          # Search window [T_min, T_min + window] for blend mode
    min_follow_s: float = 3.0           # Minimum remaining follow duration inside horizon; else pursuit mode
    capture_pos_tol_m: float = 3.0      # Skip approach when already within position and velocity tolerances
    max_capture_horizon_s: float = 45.0  # Extended horizon limit if target cannot be caught within horizon_s
    approach_grid: str = "cosine"        # "cosine" (clustered endpoints) or "uniform"
    tc_bisect_iters: int = 7             # Bisection iterations for minimum capture time T_c
    capture_vel_tol_mps: float = 2.0
    # Require drone to stay behind target and moving in its direction during the final behind_window_s before T_c
    approach_from_behind: bool = False
    behind_window_s: float = 5.0

    # Camera geometry (FLU: x forward, y left, z up)
    cam_tilt_deg: float = 45.0     # Downward optical-axis tilt: vs horizontal if cam_gimbal, else vs body x
    cam_gimbal: bool = True        # True: 1-axis pitch-stabilized gimbal; False: body-fixed camera
    gimbal_min_deg: float = -90.0  # Mechanical joint limits relative to body (+ = downward)
    gimbal_max_deg: float = 90.0
    fov_h_deg: float = 90.0        # Full horizontal field of view
    fov_v_deg: float = 73.74       # Full vertical field of view (4:3 sensor at 90 deg horizontal FOV)
    fov_margin_deg: float = 5.0    # Angular safety margin for attitude tracking error
    fov_sigma_k: float = 2.0       # Uncertainty ellipsoid multiplier k * sigma kept inside FOV
    fov_infl_cap_m: float = 5.0    # Cap on uncertainty ellipsoid inflation radius
    car_radius_m: float = 2.5      # Target bounding radius added to FOV margin
    alt_sigma_cap_m: float = 2.0   # Cap on vertical sigma when altitude filter is uninitialized
    yaw_rate_max_dps: float = 60.0
    fov_lead_s: float = 2.0        # Enforce FOV constraint this long before rendezvous

    # Objective weights and solver discretization
    w_jerk: float = 1.0
    w_acc: float = 0.1             # Acceleration energy weight added to min-jerk
    w_track: float = 30.0          # Position tracking error weight
    w_vel: float = 3.0
    sigma_ref_m: float = 5.0       # Uncertainty attenuation u = 1 / (1 + (sigma / sigma_ref)^2)
    w_fov_slack: float = 60.0
    w_safe_slack: float = 600.0
    n_app: int = 8                 # Constant-jerk segments in approach phase
    n_fol: int = 8                 # Constant-jerk segments in follow phase
    n_scp: int = 2                 # Successive convexification iterations

    def __post_init__(self) -> None:
        if not (self.v_max_mps > 0 and self.a_max_mps2 > 0 and self.dt_s > 0 and self.horizon_s > self.dt_s):
            raise ValueError("v_max, a_max, dt must be > 0 and horizon > dt")
        if self.approach_grid not in ("cosine", "uniform"):
            raise ValueError("approach_grid ∈ {cosine, uniform}")
        if self.approach_objective not in ("min_time", "blend", "min_energy"):
            raise ValueError("approach_objective ∈ {min_time, blend, min_energy}")
        if not (0.2 <= self.plan_margin <= 1.0):
            raise ValueError("plan_margin ∈ [0.2, 1]")
        if not (0.2 <= self.cruise_throttle <= 1.0):
            raise ValueError("cruise_throttle ∈ [0.2, 1]")
        if not (0.0 < self.tilt_max_deg < 80.0 and 0.0 < self.fov_h_deg < 170.0 and 0.0 < self.fov_v_deg < 170.0):
            raise ValueError("tilt ∈ (0, 80)°, FOV ∈ (0, 170)°")
        if self.thrust_acc_max_mps2 < 0 or (0 < self.thrust_acc_max_mps2 <= 9.80665):
            raise ValueError("thrust_acc_max_mps2 must be 0 (disabled) or > g (TWR > 1)")
        if not (self.behind_window_s >= 0.0):
            raise ValueError("behind_window_s ≥ 0")
        if self.n_app < 2 or self.n_fol < 2:
            raise ValueError("n_app, n_fol ≥ 2")
        if self.fov_margin_deg >= 0.5 * min(self.fov_h_deg, self.fov_v_deg):
            raise ValueError("fov_margin must be smaller than half the FOV")

    @classmethod
    def fpv(cls, v_target_peak_mps: float, ratio: float = 2.5, **kw) -> "PlannerParams":
        """High-speed FPV drone preset with v_max = ratio * v_target_peak_mps and TWR 6; override via **kw."""
        base = dict(v_max_mps=ratio * v_target_peak_mps, a_max_mps2=30.0, vz_up_max_mps=20.0, vz_dn_max_mps=20.0,
                    az_up_max_mps2=25.0, az_dn_max_mps2=8.0, j_max_mps3=120.0, tilt_max_deg=70.0, drag_per_m=0.006,
                    thrust_acc_max_mps2=6.0 * 9.80665, yaw_rate_max_dps=360.0, horizon_s=20.0, tau_link_s=0.05,
                    tau_dyn_s=0.10, safe_dist_m=1.0, max_height_above_car_m=250.0, capture_pos_tol_m=3.0,
                    capture_vel_tol_mps=3.0, time_margin_s=0.3, n_scp=3,
                    n_app=12)
        base.update(kw)
        return cls(**base)


@dataclass
class DroneState:
    t_s: float
    p_enu: np.ndarray            # (3,) [E, N, U]
    v_enu: np.ndarray            # (3,)
    yaw_rad: float = 0.0         # ENU yaw
    a_enu: Optional[np.ndarray] = None   # (3,) current acceleration (None treated as 0); preserves jerk continuity on replan


@dataclass
class CarState:
    """Current estimated target state (k = 0 preceding the prediction table starting at k = 1)."""

    t_s: float
    p_enu: np.ndarray            # (3,)
    v_enu: np.ndarray            # (3,)
    psi_rad: float = math.nan    # NaN if heading is undefined by the motion model


@dataclass
class PlanTable:
    """Planned drone trajectory sampled uniformly at `dt_s`; row 0 is the initial drone state."""

    t_s: np.ndarray
    p_enu: np.ndarray            # (N, 3)
    v_enu: np.ndarray            # (N, 3)
    a_enu: np.ndarray            # (N, 3)
    yaw_rad: np.ndarray          # (N,) desired ENU yaw
    phase: np.ndarray            # (N,) PHASE_APPROACH | PHASE_FOLLOW
    t_ref_s: float = 0.0
    planner: str = ""
    clock: str = "SIM"
    info: dict = field(default_factory=dict)   # Solver diagnostics (status, T_c_s, solve_ms, yaw_rate_rad, etc.)
    _yaw_unwrapped: np.ndarray = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self.t_s = np.asarray(self.t_s, float)
        self.p_enu, self.v_enu, self.a_enu = (np.asarray(a, float) for a in (self.p_enu, self.v_enu, self.a_enu))
        self.yaw_rad = np.asarray(self.yaw_rad, float)
        self.phase = np.asarray(self.phase, int)
        n = self.t_s.shape[0]
        for name in ("p_enu", "v_enu", "a_enu"):
            if getattr(self, name).shape != (n, 3):
                raise ValueError(f"{name} must have shape ({n}, 3)")
        if self.yaw_rad.shape != (n,) or self.phase.shape != (n,):
            raise ValueError("yaw_rad/phase must have N elements")
        if n < 2 or not np.all(np.diff(self.t_s) > 0):
            raise ValueError("PlanTable requires >= 2 rows with strictly increasing t_s")
        self._yaw_unwrapped = np.unwrap(self.yaw_rad)

    def __len__(self) -> int:
        return self.t_s.shape[0]

    def acc_at(self, t: float) -> np.ndarray:
        """Linearly interpolate acceleration at time t, clamped to table endpoints."""
        t = float(np.clip(t, self.t_s[0], self.t_s[-1]))
        return np.array([np.interp(t, self.t_s, self.a_enu[:, i]) for i in range(3)])

    def at(self, t: float):
        """Linearly interpolate (p_enu, v_enu, yaw_rad) at time t, clamped to table endpoints."""
        t = float(np.clip(t, self.t_s[0], self.t_s[-1]))
        p = np.array([np.interp(t, self.t_s, self.p_enu[:, i]) for i in range(3)])
        v = np.array([np.interp(t, self.t_s, self.v_enu[:, i]) for i in range(3)])
        yaw = float(wrap_pi(np.interp(t, self.t_s, self._yaw_unwrapped)))
        return p, v, yaw

    # Export geodetic/NED columns for MAVLink global setpoints alongside ENU columns for inspection
    def to_dataframe(self, frame: GeoFrame):
        import pandas as pd

        lat, lon, alt = frame.enu_to_geodetic(self.p_enu)
        v_ned = frame.vel_enu_to_ned(self.v_enu, lat, lon)
        a_ned = frame.vel_enu_to_ned(self.a_enu, lat, lon)
        cols = {
            "t_s": self.t_s, "lat_deg": lat, "lon_deg": lon, "alt_amsl_m": alt,
            "vN_mps": v_ned[:, 0], "vE_mps": v_ned[:, 1], "vD_mps": v_ned[:, 2],
            "aN_mps2": a_ned[:, 0], "aE_mps2": a_ned[:, 1], "aD_mps2": a_ned[:, 2],
            "yaw_bearing_rad": yaw_enu_to_bearing(self.yaw_rad),
            "pE_m": self.p_enu[:, 0], "pN_m": self.p_enu[:, 1], "pU_m": self.p_enu[:, 2],
            "vE_enu_mps": self.v_enu[:, 0], "vN_enu_mps": self.v_enu[:, 1], "vU_enu_mps": self.v_enu[:, 2],
            "yaw_enu_rad": self.yaw_rad, "phase": [PHASE_NAMES.get(int(k), str(k)) for k in self.phase],
        }
        return pd.DataFrame(cols)

    def to_csv(self, path: Union[str, Path], frame: GeoFrame) -> None:
        header = (f"# schema={PLAN_SCHEMA}\n# clock={self.clock}\n# t_ref_s={self.t_ref_s!r}\n# planner={self.planner}\n"
                  f"# alt_datum=AMSL\n# vel_frame=NED\n# yaw=bearing_rad_from_North_clockwise\n")
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            f.write(header)
            self.to_dataframe(frame).to_csv(f, index=False, lineterminator="\n", float_format="%.9g")


def drag_terminal_speed(a_eq: float, prm: PlannerParams) -> float:
    """Return speed v > 0 where drag (c_lin + c_d * v) * v equals a_eq, or inf if drag is zero."""
    c1, c2 = max(prm.drag_lin_per_s, 0.0), max(prm.drag_per_m, 0.0)
    if c2 > 0:
        return (-c1 + math.sqrt(c1 * c1 + 4.0 * c2 * a_eq)) / (2.0 * c2)
    return a_eq / c1 if c1 > 0 else math.inf


def effective_limits(prm: PlannerParams, g: float = 9.80665) -> dict:
    """Compute effective horizontal speed/acceleration limits enforced by the planner and which constraint binds.

    Matches SocpPlanner scaling with m = plan_margin and c = cruise_throttle:
      a_h <= min(a_max * m, tan(tilt) * m * g, sqrt(T^2 - g^2)), where T = g + m * (T_max - g)
      v_top = min(v_max, 0.97 * v_term(a_eq)), v_h = c * v_top.
    """
    m, c = prm.plan_margin, prm.cruise_throttle
    tanb = math.tan(math.radians(prm.tilt_max_deg)) * m
    thr = g + m * (prm.thrust_acc_max_mps2 - g) if prm.thrust_acc_max_mps2 > 0 else math.inf
    a_thr = math.sqrt(max(thr ** 2 - g ** 2, 0.0)) if math.isfinite(thr) else math.inf
    a_cands = {"a_max": prm.a_max_mps2 * m, "tilt": tanb * g, "thrust": a_thr}
    a_bind = min(a_cands, key=a_cands.get)
    a_eq = min(tanb * g, a_thr)
    v_term = drag_terminal_speed(a_eq, prm)
    v_cands = {"v_max": prm.v_max_mps, ("drag+tilt" if tanb * g <= a_thr else "drag+thrust"): 0.97 * v_term}
    v_bind = min(v_cands, key=v_cands.get)
    v_top = v_cands[v_bind]
    return dict(v_h_mps=c * v_top, v_top_mps=v_top, v_binding=v_bind, a_h_mps2=a_cands[a_bind], a_binding=a_bind,
                v_term_mps=v_term, margin=m, cruise_throttle=c)


class Planner(ABC):
    """Abstract receding-horizon trajectory planner interface."""

    name: str = "base"

    @abstractmethod
    def plan(self, drone: DroneState, car: ENUPrediction, car0: CarState, prm: PlannerParams) -> PlanTable:
        """Compute a PlanTable given current drone state, target prediction table (k = 1..N), and car0 (k = 0)."""


def steady_follow_pitch_deg(v_target_mps: float, prm: PlannerParams, g: float = 9.80665) -> float:
    """Compute steady nose-down pitch [deg] while following a constant-velocity target at equal altitude.

    Only the along-sight velocity component induces pitch (lateral offset induces roll); clamped to tilt_max_deg.
    """
    v = abs(float(v_target_mps))
    r = math.hypot(prm.offset_dx_m, prm.offset_dy_m)
    v_f = v * (-prm.offset_dx_m) / r if r > 1e-9 else 0.0
    th = math.degrees(math.atan2((prm.drag_lin_per_s + prm.drag_per_m * v) * v_f, g))
    return max(-prm.tilt_max_deg, min(prm.tilt_max_deg, th))


def auto_cam_tilt_deg(v_target_mps: float, prm: PlannerParams) -> float:
    """Compute cam_tilt_deg (+ = downward) to aim the optical axis directly at the target during steady following.

    With a pitch gimbal, returns the geometric depression angle; with a fixed camera, subtracts steady drone pitch.
    Rounded to 0.1 deg within [-90, 90].
    """
    r = math.hypot(prm.offset_dx_m, prm.offset_dy_m)
    delta = math.degrees(math.atan2(prm.offset_h_m, r))
    gamma = delta if prm.cam_gimbal else delta - steady_follow_pitch_deg(v_target_mps, prm)
    return round(max(-90.0, min(90.0, gamma)), 1)
