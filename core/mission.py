from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .geo import wrap_pi
from .planner_api import PHASE_FOLLOW, CarState, DroneState, PlannerParams, PlanTable
from .predictor import ENUPrediction

PHASE_TRACKING, PHASE_GO, PHASE_HOVER = "tracking", "go", "hover"
STATUS_HOVER = "hover"
G = 9.80665


def slice_prediction(pred: ENUPrediction, t_now: float, min_rows: int = 2) -> Optional[ENUPrediction]:
    """Slice rows with t > t_now and set t_ref_s = t_now. Returns None if fewer than min_rows remain."""
    keep = pred.t_s > t_now + 1e-9
    if int(keep.sum()) < min_rows:
        return None
    return replace(pred, t_ref_s=float(t_now), t_s=pred.t_s[keep], p_enu=pred.p_enu[keep], v_enu=pred.v_enu[keep],
                   sigma_p_enu=pred.sigma_p_enu[keep], sigma_v_enu=pred.sigma_v_enu[keep],
                   cov_pv_en=pred.cov_pv_en[keep], psi_rad=pred.psi_rad[keep])


def car_state_at(pred: ENUPrediction, car0: CarState, t: float) -> CarState:
    """Linearly interpolate predicted target state at time t between car0 and pred rows, clamped to table bounds."""
    ts = np.concatenate([[car0.t_s], pred.t_s])
    ps = np.vstack([car0.p_enu, pred.p_enu])
    vs = np.vstack([car0.v_enu, pred.v_enu])
    t = float(np.clip(t, ts[0], ts[-1]))
    p = np.array([np.interp(t, ts, ps[:, i]) for i in range(3)])
    v = np.array([np.interp(t, ts, vs[:, i]) for i in range(3)])
    psi_all = np.concatenate([[car0.psi_rad], pred.psi_rad])
    ok = np.isfinite(psi_all)
    psi = math.nan
    if ok.any():
        psi = float(wrap_pi(np.interp(t, ts[ok], np.unwrap(psi_all[ok]))))
    return CarState(t_s=t, p_enu=p, v_enu=v, psi_rad=psi)


class ArrivalDetector:
    """Detect arrival at the follow point from measured drone state relative to the estimated follow point.

    Triggers once via either:
      * capture: |p - p_follow| <= pos_tol_m and |v - v*| <= vel_tol_mps;
      * steady: |v - v*| <= vel_tol_mps, |p - p_follow| <= steady_max_m, and distance varies by less
        than steady_band_m for steady_hold_s (handles constrained offsets such as altitude/FOV/d_min).
    """

    def __init__(self, pos_tol_m: float, vel_tol_mps: float, steady_hold_s: float = 3.0, steady_band_m: float = 1.0,
                 steady_max_m: float = 15.0) -> None:
        self.pos_tol_m, self.vel_tol_mps = pos_tol_m, vel_tol_mps
        self.steady_hold_s, self.steady_band_m, self.steady_max_m = steady_hold_s, steady_band_m, steady_max_m
        self.reset()

    def reset(self) -> None:
        self.t_s: Optional[float] = None          # Arrival timestamp; None before arrival
        self.mode = ""                            # "capture" | "steady"
        self.d_m = self.dv_mps = math.nan         # Position and velocity errors at arrival
        self._t0 = self._d0 = math.nan

    @property
    def arrived(self) -> bool:
        return self.t_s is not None

    def update(self, t: float, d: float, dv: float) -> bool:
        """Update with d = |p - p_follow| and dv = |v - v*|. Returns True once on initial arrival."""
        if self.t_s is not None or not (math.isfinite(d) and math.isfinite(dv)):
            return False
        if d <= self.pos_tol_m and dv <= self.vel_tol_mps:
            self.t_s, self.mode, self.d_m, self.dv_mps = t, "capture", d, dv
            return True
        if dv > self.vel_tol_mps or d > self.steady_max_m:
            self._t0 = math.nan
            return False
        if math.isnan(self._t0) or abs(d - self._d0) > self.steady_band_m:
            self._t0, self._d0 = t, d
        elif t - self._t0 >= self.steady_hold_s:
            self.t_s, self.mode, self.d_m, self.dv_mps = t, "steady", d, dv
            return True
        return False


@dataclass
class ApproachLock:
    """Lock the first valid open-loop approach plan until its rendezvous time t_capture_s.

    Prevents unnecessary replanning jitter during open-loop approach on a frozen prediction table.
    Aborts and unlocks if measured drone position or velocity diverges beyond abort_m / abort_mps.
    """

    abort_m: float = 15.0
    abort_mps: float = 6.0
    t_until_s: Optional[float] = None     # Locked until this rendezvous timestamp
    n_locks: int = 0
    n_aborts: int = 0
    last_abort: str = ""

    @property
    def active(self) -> bool:
        return self.t_until_s is not None

    def reset(self) -> None:
        self.t_until_s = None

    def hold(self, plan: Optional[PlanTable], drone: DroneState) -> bool:
        """Return True to keep `plan` without replanning; False (and unlock) if expired or diverged."""
        if self.t_until_s is None or plan is None:
            return False
        t = float(drone.t_s)
        if t >= self.t_until_s or not (plan.t_s[0] <= t <= plan.t_s[-1]):
            self.t_until_s = None
            return False
        p, v, _ = plan.at(t)
        dp, dv = float(np.linalg.norm(p - drone.p_enu)), float(np.linalg.norm(v - drone.v_enu))
        if dp > self.abort_m or dv > self.abort_mps:
            self.t_until_s = None
            self.n_aborts += 1
            self.last_abort = f"t={t:.2f}: drone {dp:.1f} m / {dv:.1f} m/s off the locked approach -> replan from measured state"
            return False
        return True

    def offer(self, plan: PlanTable, t_now: float) -> bool:
        """Lock a newly computed plan if it has a valid future rendezvous inside the table."""
        tc = plan.info.get("t_capture_s")
        if plan.info.get("status") != "ok" or tc is None or not math.isfinite(tc) or not (t_now < tc <= plan.t_s[-1]):
            return False
        self.t_until_s = float(tc)
        self.n_locks += 1
        return True


def brake_plan(drone: DroneState, prm: PlannerParams, horizon_s: Optional[float] = None) -> PlanTable:
    """Analytic braking trajectory to hover within horizontal tilt/accel and vertical accel limits."""
    H = prm.horizon_s if horizon_s is None else float(horizon_s)
    n = int(round(H / prm.dt_s)) + 1
    trel = prm.dt_s * np.arange(n)
    p0 = np.asarray(drone.p_enu, float)
    v0 = np.asarray(drone.v_enu, float)
    a_h = prm.plan_margin * min(prm.a_max_mps2, G * math.tan(math.radians(prm.tilt_max_deg)))
    p = np.repeat(p0[None, :], n, axis=0)
    v = np.zeros((n, 3))
    a = np.zeros((n, 3))
    vh = v0[:2]
    sh = float(np.linalg.norm(vh))
    if sh > 1e-9:
        d = vh / sh
        ts = sh / a_h
        tt = np.minimum(trel, ts)
        p[:, :2] += d[None, :] * (sh * tt - 0.5 * a_h * tt * tt)[:, None]
        v[:, :2] = d[None, :] * np.maximum(sh - a_h * trel, 0.0)[:, None]
        a[:, :2] = np.where((trel < ts)[:, None], -a_h * d[None, :], 0.0)
    vz = float(v0[2])
    if abs(vz) > 1e-9:
        az = prm.plan_margin * (prm.az_dn_max_mps2 if vz > 0 else prm.az_up_max_mps2)   # Climbing -> decelerate downward
        ts = abs(vz) / az
        tt = np.minimum(trel, ts)
        sgn = math.copysign(1.0, vz)
        p[:, 2] += sgn * (abs(vz) * tt - 0.5 * az * tt * tt)
        v[:, 2] = sgn * np.maximum(abs(vz) - az * trel, 0.0)
        a[:, 2] = np.where(trel < ts, -sgn * az, 0.0)
    info = dict(status=STATUS_HOVER, solve_ms=0.0)
    return PlanTable(t_s=drone.t_s + trel, p_enu=p, v_enu=v, a_enu=a, yaw_rad=np.full(n, float(drone.yaw_rad)),
                     phase=np.full(n, PHASE_FOLLOW), t_ref_s=drone.t_s, planner="brake-hover", info=info)


def extrapolate_cv(pred: ENUPrediction, t_until: float) -> ENUPrediction:
    """Extend a prediction table past its last row to t_until using constant-velocity propagation and F P F^T covariance."""
    tL = float(pred.t_s[-1])
    if t_until <= tL + 1e-9:
        return pred
    dt = float(pred.t_s[-1] - pred.t_s[-2]) if len(pred) >= 2 else 0.5
    dt = dt if dt > 1e-6 else 0.5
    dts = dt * np.arange(1, int(math.ceil((t_until - tL) / dt)) + 1)
    pL, vL = pred.p_enu[-1], pred.v_enu[-1]
    sp, sv, PL = pred.sigma_p_enu[-1], pred.sigma_v_enu[-1], pred.cov_pv_en[-1]
    I2 = np.eye(2)
    covs = []
    for d in dts:
        F = np.block([[I2, d * I2], [np.zeros((2, 2)), I2]])
        covs.append(F @ PL @ F.T)
    covs = np.array(covs)
    sig_p = np.column_stack([np.sqrt(np.maximum(covs[:, 0, 0], 0)), np.sqrt(np.maximum(covs[:, 1, 1], 0)),
                             np.sqrt(sp[2] ** 2 + (sv[2] * dts) ** 2)])
    return replace(pred, t_s=np.concatenate([pred.t_s, tL + dts]),
                   p_enu=np.vstack([pred.p_enu, pL + dts[:, None] * vL]), v_enu=np.vstack([pred.v_enu, np.tile(vL, (dts.size, 1))]),
                   sigma_p_enu=np.vstack([pred.sigma_p_enu, sig_p]), sigma_v_enu=np.vstack([pred.sigma_v_enu, np.tile(sv, (dts.size, 1))]),
                   cov_pv_en=np.concatenate([pred.cov_pv_en, covs]), psi_rad=np.concatenate([pred.psi_rad, np.full(dts.size, pred.psi_rad[-1])]))


@dataclass
class FrozenTarget:
    """Frozen prediction table and k = 0 estimate captured at t_go for open-loop planning.

    When extend=True, extends past the original table horizon via constant-velocity extrapolation so
    at least extend_horizon_s remains ahead of t_now. When extend=False, returns None once exhausted.
    """

    pred: ENUPrediction
    car0: CarState
    t_go_s: float
    end_margin_s: float = 1.0           # Margin before end of original table treated as exhausted
    extend: bool = True
    extend_horizon_s: float = 60.0      # Minimum remaining horizon when extending

    def __post_init__(self) -> None:
        self._ext = self.pred

    @property
    def t_end_s(self) -> float:
        """End time of the original prediction table before any constant-velocity extension."""
        return float(self.pred.t_s[-1]) - self.end_margin_s

    def past_table(self, t_now: float) -> bool:
        return t_now >= self.t_end_s - 1e-9

    def exhausted(self, t_now: float) -> bool:
        return (not self.extend) and self.past_table(t_now)

    def table_until(self, t_until: float) -> ENUPrediction:
        """Return the frozen table (extended if enabled) covering at least t_until."""
        if self.extend and float(self._ext.t_s[-1]) < t_until:
            self._ext = extrapolate_cv(self._ext, t_until + self.extend_horizon_s)   # Extend in chunks
        return self._ext

    def state_at(self, t: float) -> CarState:
        """Return unadjusted frozen target state at time t, extending if necessary."""
        return car_state_at(self.table_until(t + self.end_margin_s), self.car0, t)

    def at(self, t_now: float):
        """Return (sliced prediction from t_now, predicted CarState at t_now), or None if exhausted."""
        if self.exhausted(t_now):
            return None
        pr = self.table_until(t_now + self.extend_horizon_s) if self.extend else self.pred
        sl = slice_prediction(pr, t_now)
        if sl is None:
            return None
        return sl, car_state_at(pr, self.car0, t_now)
