from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import cvxpy as cp
from scipy.interpolate import CubicHermiteSpline

from .camera_mount import camera_axes_body, mount_kw
from .geo import wrap_pi, yaw_enu_to_bearing
from .planner_api import (PHASE_APPROACH, PHASE_FOLLOW, CarState, DroneState, PlanTable, Planner, PlannerParams,
                          effective_limits)
from .predictor import ENUPrediction

G = 9.80665
# SOCP solver selection: "auto" prefers MOSEK if installed/licensed, else falls back to CLARABEL
SOLVER_ENV = "DRONE_CHASE_SOLVER"
FALLBACK_SOLVER = "CLARABEL"
# Single-threaded MOSEK avoids thread-launch overhead on small (~16-segment) SOCPs
SOLVER_OPTS: Dict[str, dict] = {"MOSEK": {"mosek_params": {"MSK_IPAR_NUM_THREADS": 1}}}
W_HARD = 1.0e6          # Large slack penalty for soft-hardened altitude/speed bounds if initial state violates them
PURSUIT_E_HUB_M = 50.0      # Huber-like distance scale capping pursuit tracking gradient
STATUS_OK, STATUS_FOLLOW, STATUS_PURSUIT, STATUS_BRAKE = "ok", "follow", "pursuit", "fallback_brake"
KEEP_POS_TOL_M, KEEP_VEL_TOL_MPS = 1.0, 0.5   # Keep previous capture plan only while drone tracks it closely
# Warm start of the T_c search from the rendezvous of the previous plan:
WARM_WINDOW_S = 0.4           # Test hint - window: infeasible => T_min lies in (hint - window, hint]
WARM_BISECT_ITERS = 2         # Resolution window / 2^n = 0.1 s
WARM_TC_MIN_S = 0.3           # Closer than this to rendezvous: switch directly to follow mode
CAPTURE_BUMPS_S = (0.0, 0.15, 0.4, 1.0)   # Rendezvous delays tried if SCP re-linearization is infeasible
ARRIVE_V_FRAC = 0.98          # Cruise speed fraction used for achievable rendezvous velocity when target is faster


def fill_psi(psi: np.ndarray, v_enu: np.ndarray, psi0: float) -> np.ndarray:
    """Fill NaN headings using velocity direction when |v| > 0.5 m/s, then forward-fill the last valid heading."""
    out = np.array(psi, float)
    speed = np.hypot(v_enu[:, 0], v_enu[:, 1])
    use_v = ~np.isfinite(out) & (speed > 0.5)
    out[use_v] = np.arctan2(v_enu[use_v, 1], v_enu[use_v, 0])
    last = psi0 if math.isfinite(psi0) else 0.0
    for i in range(out.size):
        if np.isfinite(out[i]):
            last = out[i]
        else:
            out[i] = last
    return out


class _Target:
    """C^1 cubic Hermite spline of target position P(t), offset follow point T(t), and covariance in absolute time."""

    def __init__(self, car: ENUPrediction, car0: CarState, prm: PlannerParams) -> None:
        tc = np.concatenate([[car0.t_s], car.t_s])
        keep = np.concatenate([[True], np.diff(tc) > 1e-9])
        tc = tc[keep]
        pc = np.vstack([car0.p_enu, car.p_enu])[keep]
        vc = np.vstack([car0.v_enu, car.v_enu])[keep]
        psi0 = car0.psi_rad if math.isfinite(car0.psi_rad) else math.nan
        psi_pred = fill_psi(car.psi_rad, car.v_enu, psi0)
        first = psi0 if math.isfinite(psi0) else psi_pred[0]
        psi = np.unwrap(np.concatenate([[first], psi_pred]))[keep]
        speed = np.hypot(vc[:, 0], vc[:, 1])
        dpsi = np.gradient(psi, tc)
        dpsi[speed < 0.5] = 0.0                       # Heading rate is undefined when nearly stationary
        c, s = np.cos(psi), np.sin(psi)
        dE = c * prm.offset_dx_m - s * prm.offset_dy_m
        dN = s * prm.offset_dx_m + c * prm.offset_dy_m
        Tp = pc + np.column_stack([dE, dN, np.full_like(dE, prm.offset_h_m)])
        Tv = vc + np.column_stack([-dpsi * dN, dpsi * dE, np.zeros_like(dE)])   # d/dt R(psi)d = psi_dot * J * R(psi)d
        self.t_lo, self.t_hi = float(tc[0]), float(tc[-1])
        self._T = CubicHermiteSpline(tc, Tp, Tv, axis=0)
        self._C = CubicHermiteSpline(tc, pc, vc, axis=0)
        self._tc, self._psi = tc, psi
        # 3x3 target position covariance: correlated [E, N] from EKF plus capped vertical variance
        tp = car.t_s
        cov = car.cov_pv_en[:, :2, :2]
        su = np.minimum(car.sigma_p_enu[:, 2], prm.alt_sigma_cap_m)
        self._tp = tp
        self._cov = np.stack([cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1], su ** 2], axis=1)

    def _eval(self, spl: CubicHermiteSpline, t, der: int = 0):
        """Evaluate spline inside [t_lo, t_hi] and extrapolate at constant velocity beyond t_hi."""
        t = np.asarray(t, dtype=float)
        tc = np.clip(t, self.t_lo, self.t_hi)
        if der:
            out = spl(tc, der)
            if der >= 2:
                out = out * (t <= self.t_hi)[..., None]          # Zero acceleration under constant-velocity extrapolation
            return out
        over = np.maximum(t - self.t_hi, 0.0)
        return spl(tc) + over[..., None] * spl(self.t_hi, 1)

    def T(self, t):
        return self._eval(self._T, t)

    def Tdot(self, t):
        return self._eval(self._T, t, 1)

    def Tddot(self, t):
        return self._eval(self._T, t, 2)

    def car(self, t):
        return self._eval(self._C, t)

    def psi(self, t):
        return np.interp(t, self._tc, self._psi)

    def cov3(self, t) -> np.ndarray:
        t = np.atleast_1d(t)
        a = [np.interp(t, self._tp, self._cov[:, i]) for i in range(4)]
        S = np.zeros((t.size, 3, 3))
        S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1], S[:, 2, 2] = a[0], a[1], a[1], a[2], a[3]
        return S


def achievable_velocity(v_ref, prm: PlannerParams, margin: float = ARRIVE_V_FRAC) -> np.ndarray:
    """Closest feasible drone velocity to v_ref preserving horizontal direction within cruise and climb limits."""
    v = np.array(v_ref, dtype=float, copy=True)
    vcap = margin * effective_limits(prm, G)["v_h_mps"]
    vh = np.hypot(v[..., 0], v[..., 1])
    k = np.minimum(1.0, vcap / np.maximum(vh, 1e-9))
    v[..., 0] *= k
    v[..., 1] *= k
    m = prm.plan_margin
    v[..., 2] = np.clip(v[..., 2], -margin * m * prm.vz_dn_max_mps, margin * m * prm.vz_up_max_mps)
    return v


def follow_reference(car: ENUPrediction, car0: CarState, prm: PlannerParams, t) -> np.ndarray:
    """Evaluate desired offset follow point at setpoint timestamps t (n,) -> (n, 3), latency-shifted by t + tau."""
    tau = prm.tau_link_s + prm.tau_dyn_s
    return _Target(car, car0, prm).T(np.asarray(t, dtype=float) + tau)


def condensed(seg: np.ndarray):
    """Build condensed dynamics matrices (Gp, Gv, Ga) and node times t_1..t_S for piecewise-constant jerk."""
    tn = np.concatenate([[0.0], np.cumsum(seg)])
    ti = tn[1:]
    S = seg.size
    D = seg[None, :]
    R = ti[:, None] - tn[1:][None, :]
    M = (np.arange(S)[:, None] >= np.arange(S)[None, :]).astype(float)
    Ga = D * M
    Gv = (D ** 2 / 2 + D * R) * M
    Gp = (D ** 3 / 6 + D ** 2 / 2 * R + D * R ** 2 / 2) * M
    return Gp, Gv, Ga, ti


def propagate(seg, p0, v0, a0, J):
    """Integrate piecewise-constant jerk J (S, 3) to return (P, V, A) at all S + 1 nodes."""
    S = seg.size
    P, V, A = np.empty((S + 1, 3)), np.empty((S + 1, 3)), np.empty((S + 1, 3))
    P[0], V[0], A[0] = p0, v0, a0
    for s in range(S):
        d = seg[s]
        P[s + 1] = P[s] + V[s] * d + A[s] * d * d / 2 + J[s] * d ** 3 / 6
        V[s + 1] = V[s] + A[s] * d + J[s] * d * d / 2
        A[s + 1] = A[s] + J[s] * d
    return P, V, A


def sample(seg, P, V, A, J, t):
    """Evaluate exact piecewise-cubic (p, v, a, j) at relative timestamps t."""
    tn = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.clip(np.asarray(t, float), 0.0, tn[-1])
    s = np.clip(np.searchsorted(tn, t, side="right") - 1, 0, seg.size - 1)
    l = (t - tn[s])[:, None]
    p = P[s] + V[s] * l + A[s] * l ** 2 / 2 + J[s] * l ** 3 / 6
    v = V[s] + A[s] * l + J[s] * l ** 2 / 2
    a = A[s] + J[s] * l
    return p, v, a, J[s]


def body_axes(a: np.ndarray, d: np.ndarray, yaw: np.ndarray):
    """Compute quadcopter body FLU axes (x_b, y_b, z_b) in ENU via differential flatness (thrust || a + d + g*e_z)."""
    f = a + d
    f = f + np.array([0.0, 0.0, G])
    zb = f / np.linalg.norm(f, axis=1, keepdims=True)
    xc = np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
    yb = np.cross(zb, xc)
    n = np.linalg.norm(yb, axis=1, keepdims=True)
    yb = np.where(n > 1e-6, yb / np.maximum(n, 1e-12), np.column_stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)]))
    xb = np.cross(yb, zb)
    return xb, yb, zb


def camera_axes(a, d, yaw, cam_tilt_rad, gimbal: bool = False, gimbal_min_deg: float = -90.0,
                gimbal_max_deg: float = 90.0):
    """Compute camera axes (x optical, y left, z up) in ENU for fixed or 1-axis pitch-gimbal mount."""
    xb, yb, zb = body_axes(a, d, yaw)
    return camera_axes_body(xb, yb, zb, math.degrees(cam_tilt_rad), gimbal, gimbal_min_deg, gimbal_max_deg)


def drag_accel(v: np.ndarray, c_d: float, c_lin: float = 0.0) -> np.ndarray:
    """Horizontal drag compensation acceleration d = (c_lin + c_d * |v_xy|) * v_xy."""
    if not (c_d or c_lin):
        return np.zeros_like(v)
    vh = np.hypot(v[:, 0], v[:, 1])[:, None]
    return np.column_stack([(c_lin + c_d * vh) * v[:, :2], np.zeros(v.shape[0])])


def yaw_sequence(t: np.ndarray, p: np.ndarray, car_p: np.ndarray, car_psi: np.ndarray, yaw0: float, rate_max: float,
                 rho_min: float = 2.0) -> np.ndarray:
    """Compute rate-limited yaw pointing toward the target (falling back to target heading when rho < rho_min)."""
    d = car_p[:, :2] - p[:, :2]
    tgt = np.where(np.hypot(d[:, 0], d[:, 1]) > rho_min, np.arctan2(d[:, 1], d[:, 0]), car_psi)
    out = np.empty(t.size)
    prev, tp = yaw0, 0.0
    for i in range(t.size):
        lim = rate_max * max(t[i] - tp, 0.0)
        prev = prev + float(np.clip(wrap_pi(tgt[i] - prev), -lim, lim))
        out[i] = prev
        tp = t[i]
    return wrap_pi(out)


def camera_margins(p, v, a, yaw, car_p, prm: PlannerParams) -> np.ndarray:
    """Compute angular FOV margin [deg] of target center: min(alpha_h - |az|, alpha_v - |el|); < 0 is outside."""
    ux, uy, uz = camera_axes(a, drag_accel(v, prm.drag_per_m, prm.drag_lin_per_s), yaw, math.radians(prm.cam_tilt_deg), **mount_kw(prm))
    r = car_p - p
    x, y, z = np.einsum("ij,ij->i", r, ux), np.einsum("ij,ij->i", r, uy), np.einsum("ij,ij->i", r, uz)
    behind = x <= 1e-6
    az = np.degrees(np.arctan2(np.abs(y), np.maximum(x, 1e-6)))
    el = np.degrees(np.arctan2(np.abs(z), np.maximum(x, 1e-6)))
    m = np.minimum(0.5 * prm.fov_h_deg - az, 0.5 * prm.fov_v_deg - el)
    return np.where(behind, -180.0, m)


@dataclass
class _Sol:
    seg: np.ndarray
    J: np.ndarray
    P: np.ndarray
    V: np.ndarray
    A: np.ndarray
    value: float
    sf_max: float
    ss_max: float
    Tc: Optional[float]
    capture: bool
    yaw: Optional[np.ndarray] = None


BEHIND_SEGS = 2          # Dedicated uniform segments inside the approach-from-behind window


class _SocpProblem:
    """Sparse DPP-compiled SOCP over node states (P, V, A) and piecewise-constant jerk U.
    Segment step coefficients are CVXPY parameters so one compiled problem serves any T_c grid."""

    def __init__(self, S: int, capture: bool, kc: int) -> None:
        self.S, self.capture, self.kc = S, capture, kc
        self.par: Dict[str, cp.Parameter] = {}

        def par(name, shape, **kw):
            self.par[name] = cp.Parameter(shape, **kw)
            return self.par[name]

        d1, d2, d3 = par("d1", (S, 1)), par("d2", (S, 1)), par("d3", (S, 1))
        dm1, dm2 = par("dm1", (S, 1)), par("dm2", (S, 1))            # dt/2 and dt^2/8 for midpoint velocity
        x0 = [par(n, (3,)) for n in ("p0", "v0", "a0")]
        D, Tz, Dt = par("D", (S, 3)), par("Tz", (S,)), par("Dt", (S, 3))
        vcap, ulo, uhi = par("vcap", (S,), nonneg=True), par("ulo", (S,)), par("uhi", (S,))
        vzlo, vzhi, azlo, azhi = par("vzlo", ()), par("vzhi", ()), par("azlo", ()), par("azhi", ())
        ah, jm, tanb = par("ah", (), nonneg=True), par("jm", (), nonneg=True), par("tanb", (), nonneg=True)
        Tn = par("Tn", (), nonneg=True)
        wfov, wsafe = par("wfov", (S, 4), nonneg=True), par("wsafe", (), nonneg=True)
        sj, swa = par("sj", (S, 3), nonneg=True), par("swa", (S, 3), nonneg=True)       # Square-root weights (DPP-safe)
        swt, swv = par("swt", (S, 3), nonneg=True), par("swv", (S, 3), nonneg=True)
        swtT, swvV = par("swtT", (S, 3)), par("swvV", (S, 3))                           # sqrt(w) * T, sqrt(w) * Tdot
        NF = [par(f"NF{f}", (S, 3)) for f in range(4)]
        cF = [par(f"cF{f}", (S,)) for f in range(4)]
        NS, cS = par("NS", (S, 3)), par("cS", (S,))
        NBp, cBp, NBv = par("NBp", (S, 3)), par("cBp", (S,)), par("NBv", (S, 3))     # Approach-from-behind constraints
        NBm, NBa, NBu = par("NBm", (S, 3)), par("NBa", (S, 3)), par("NBu", (S, 3))   # Midpoint velocity terms (DPP)

        self.U = U = cp.Variable((S, 3))
        P, V, A = (cp.Variable((S + 1, 3)) for _ in range(3))
        self.P, self.V, self.A = P, V, A
        self.sf = sf = cp.Variable((S, 4), nonneg=True)
        self.ss = ss = cp.Variable(S, nonneg=True)
        self.su = su = cp.Variable((S, 2), nonneg=True)       # Altitude floor/ceiling slacks for initial violations
        self.sv = sv = cp.Variable(S, nonneg=True)            # Horizontal speed cap slack
        Pn, Vn, An = P[1:], V[1:], A[1:]
        Vm = V[:-1] + cp.multiply(dm1, A[:-1]) + cp.multiply(dm2, U)
        # v is quadratic inside a segment: constrain quarter points (dt/4, 3*dt/4) to bound intra-segment overshoot
        Vq = [V[:-1] + c1 * cp.multiply(dm1, A[:-1]) + c2 * cp.multiply(dm2, U) for c1, c2 in ((0.5, 0.25), (1.5, 2.25))]
        cons = [
            P[0] == x0[0], V[0] == x0[1], A[0] == x0[2],
            Pn == P[:-1] + cp.multiply(d1, V[:-1]) + cp.multiply(d2, A[:-1]) + cp.multiply(d3, U),
            Vn == V[:-1] + cp.multiply(d1, A[:-1]) + cp.multiply(d2, U),
            An == A[:-1] + cp.multiply(d1, U),
            cp.norm(Vn[:, :2], 2, axis=1) <= vcap + sv,
            cp.norm(Vm[:, :2], 2, axis=1) <= vcap + sv,                           # Midpoint speed bound
            Vn[:, 2] >= vzlo, Vn[:, 2] <= vzhi, Vm[:, 2] >= vzlo, Vm[:, 2] <= vzhi,
            cp.norm(Vq[0][:, :2], 2, axis=1) <= vcap + sv, cp.norm(Vq[1][:, :2], 2, axis=1) <= vcap + sv,
            Vq[0][:, 2] >= vzlo, Vq[0][:, 2] <= vzhi, Vq[1][:, 2] >= vzlo, Vq[1][:, 2] <= vzhi,
            cp.norm(An[:, :2], 2, axis=1) <= ah,
            An[:, 2] >= azlo, An[:, 2] <= azhi,
            cp.norm(An[:, :2] + D[:, :2], 2, axis=1) <= tanb * An[:, 2] + Tz,       # Tilt SOC with frozen drag
            cp.norm(An + Dt, 2, axis=1) <= Tn,                                      # Thrust SOC: |a + d + g*e_z| <= TWR*g
            cp.norm(U, 2, axis=1) <= jm,
            Pn[:, 2] + su[:, 0] >= ulo, Pn[:, 2] - su[:, 1] <= uhi,
            cp.sum(cp.multiply(NS, Pn), axis=1) + cS + ss >= 0,
            cp.sum(cp.multiply(NBp, Pn), axis=1) + cBp >= 0,                       # Stay behind target: h_hat . (c - p) >= 0
            cp.sum(cp.multiply(NBv, Vn), axis=1) >= 0,                             # Move along target: h_hat . v >= 0
            cp.sum(cp.multiply(NBm, V[:-1]) + cp.multiply(NBa, A[:-1]) + cp.multiply(NBu, U), axis=1) >= 0,   # Midpoint velocity alignment
        ]
        cons += [cp.sum(cp.multiply(NF[f], Pn), axis=1) + cF[f] + sf[:, f] >= 0 for f in range(4)]
        if capture:
            Tp, Tv, Ta = par("Tp", (3,)), par("Tv", (3,)), par("Ta", (3,))
            # Match position, velocity, and acceleration at rendezvous to avoid high-accel overshoot at T_c
            cons += [P[kc + 1] == Tp, V[kc + 1] == Tv, A[kc + 1] == Ta]
        obj = (cp.sum_squares(cp.multiply(sj, U))                  # sum dt * w_j |j|^2
               + cp.sum_squares(cp.multiply(swa, An))              # sum dt * w_a |a|^2
               + cp.sum_squares(cp.multiply(swt, Pn) - swtT)       # sum dt * u * w_t |p - T|^2
               + cp.sum_squares(cp.multiply(swv, Vn) - swvV)       # sum dt * u * w_v |v - Tdot|^2
               + cp.sum(cp.multiply(wfov, sf)) + wsafe * cp.sum(ss) + W_HARD * (cp.sum(su) + cp.sum(sv)))
        self.prob = cp.Problem(cp.Minimize(obj), cons)
        if not self.prob.is_dcp(dpp=True):
            raise RuntimeError("optimization problem is not DPP")

    def solve(self, values: Dict[str, np.ndarray], owner: "SocpPlanner") -> Optional[Tuple[np.ndarray, float, float, float, float, float]]:
        for k, v in values.items():
            self.par[k].value = v
        solver = owner.solver
        try:
            self.prob.solve(solver=solver, verbose=False, **SOLVER_OPTS.get(solver, {}))
        except cp.error.SolverError:
            return None
        except Exception as e:                       # Disable unavailable solver (e.g., missing MOSEK license) and retry fallback
            if solver == FALLBACK_SOLVER:
                raise
            owner._disable(solver, e)
            try:
                self.prob.solve(solver=owner.solver, verbose=False, **SOLVER_OPTS.get(owner.solver, {}))
            except cp.error.SolverError:
                return None
        if self.prob.status not in ("optimal", "optimal_inaccurate") or self.U.value is None:
            return None
        return (np.array(self.U.value), float(self.prob.value),
                float(np.max(self.sf.value)) if self.sf.value is not None else 0.0,
                float(np.max(self.ss.value)) if self.ss.value is not None else 0.0,
                float(np.max(self.sv.value)) if self.sv.value is not None else 0.0,
                float(np.max(self.su.value)) if self.su.value is not None else 0.0)


class _Run:
    def __init__(self, owner: "SocpPlanner", drone: DroneState, car: ENUPrediction, car0: CarState,
                 prm: PlannerParams) -> None:
        self.o, self.drone, self.prm = owner, drone, prm
        self.tgt = _Target(car, car0, prm)
        self.H = float(prm.horizon_s)
        self.K, self.M = prm.n_app, prm.n_fol
        self.S = self.K + self.M
        self.tau = prm.tau_link_s + prm.tau_dyn_s
        self.t0 = float(drone.t_s)
        self.p0 = np.asarray(drone.p_enu, float)
        self.v0 = np.asarray(drone.v_enu, float)
        self.a0 = np.zeros(3) if drone.a_enu is None else np.asarray(drone.a_enu, float)
        self.yaw0 = float(drone.yaw_rad)
        m = prm.plan_margin
        self.ahmax, self.jmax = prm.a_max_mps2 * m, prm.j_max_mps3 * m
        self.tanb = math.tan(math.radians(prm.tilt_max_deg)) * m
        self.thr = G + m * (prm.thrust_acc_max_mps2 - G) if prm.thrust_acc_max_mps2 > 0 else 1.0e3   # Apply margin to thrust surplus over g
        self.vmax = effective_limits(prm, G)["v_h_mps"]
        v0h = float(np.hypot(self.v0[0], self.v0[1]))
        self.tol_v = 0.05 + max(0.0, v0h - self.vmax)                  # Permit only pre-existing initial speed excess
        self.behind_on = prm.approach_from_behind and self._behind_needed()
        if self.behind_on:
            # Add dedicated segments for the approach-from-behind window without coarsening the initial approach grid
            self.K += BEHIND_SEGS
            self.S = self.K + self.M
        cz = float(np.asarray(self.tgt.car(np.array([self.t0 + self.tau])))[0, 2])
        lo_u, hi_u = max(cz + prm.min_clear_over_car_m, prm.u_min_m), min(cz + prm.max_height_above_car_m, prm.u_max_m)
        self.tol_u = 1.0e6 if (self.p0[2] < lo_u - 0.3 or self.p0[2] > hi_u + 0.3) else 0.3   # Allow altitude slack if initially outside bounds
        self.n_solves = 0
        self.cache: Dict[float, Optional[_Sol]] = {}
        self.tc_hint: Optional[float] = None       # Remaining time to previous plan's rendezvous (set by SocpPlanner.plan)
        self.warm = False

    def _abs(self, s):
        return self.t0 + self.tau + s

    def _guess(self, ti: np.ndarray, Tend: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cubic Hermite initial guess from (p0, v0) to (T(Tend), Tdot(Tend)) for freezing drag/attitude."""
        Tend = max(Tend, 0.5)
        u = np.minimum(ti / Tend, 1.0)[:, None]
        pe, ve = self.tgt.T(self._abs(Tend)), self.tgt.Tdot(self._abs(Tend))
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        p = h00 * self.p0 + h10 * Tend * self.v0 + h01 * pe + h11 * Tend * ve
        d1 = (6 * u ** 2 - 6 * u) * self.p0 + (3 * u ** 2 - 4 * u + 1) * Tend * self.v0 + (-6 * u ** 2 + 6 * u) * pe + (3 * u ** 2 - 2 * u) * Tend * ve
        d2 = (12 * u - 6) * self.p0 + (6 * u - 4) * Tend * self.v0 + (-12 * u + 6) * pe + (6 * u - 2) * Tend * ve
        v, a = d1 / Tend, d2 / Tend ** 2
        late = ti > Tend
        if np.any(late):
            ta = self._abs(ti[late])
            p[late], v[late], a[late] = self.tgt.T(ta), self.tgt.Tdot(ta), 0.0
        return p, v, a

    def _values(self, seg, Tc, capture, att, fov_from, use_safe) -> Dict[str, np.ndarray]:
        prm, S = self.prm, seg.size
        ti = np.cumsum(seg)
        ta = self._abs(ti)
        Tn, Tvn, Cn = self.tgt.T(ta), self.tgt.Tdot(ta), self.tgt.car(ta)
        Sig = self.tgt.cov3(ta)
        pg, vg, ag, yawg = att
        v0h = float(np.hypot(self.v0[0], self.v0[1]))
        vcap = np.maximum(self.vmax, v0h - 0.5 * self.ahmax * ti)               # Ramp speed cap down smoothly if v0 > vmax
        vh = np.maximum(np.hypot(vg[:, 0], vg[:, 1]), 1e-9)
        vg = vg * np.minimum(1.0, vcap / vh)[:, None]                          # Clamp guessed speed before evaluating drag
        D = drag_accel(vg, prm.drag_per_m, prm.drag_lin_per_s)
        ulo = np.maximum(Cn[:, 2] + prm.min_clear_over_car_m, prm.u_min_m)
        uhi = np.minimum(Cn[:, 2] + prm.max_height_above_car_m, prm.u_max_m)
        ulo = np.minimum(ulo, self.p0[2] + 0.3 * prm.vz_up_max_mps * prm.plan_margin * ti)         # Allow gradual climb if below floor
        uhi = np.maximum(uhi, self.p0[2] - 0.3 * prm.vz_dn_max_mps * prm.plan_margin * ti)
        sig_h = np.sqrt(0.5 * (Sig[:, 0, 0] + Sig[:, 1, 1]))
        u = 1.0 / (1.0 + (sig_h / prm.sigma_ref_m) ** 2)                            # Down-weight uncertain horizon steps
        trk = np.zeros(S)
        if capture:
            trk[self.K:] = 1.0                                                       # Track follow point only after capture node
        else:
            trk[:] = 1.0
        wt = prm.w_track * u * seg * trk
        if self.mode == STATUS_PURSUIT:
            # Cap tracking gradient at large ranges (IRLS/Huber weighting) so speed slack is never overpowered
            e0 = np.linalg.norm(Tn - self.p0, axis=1)
            wt = wt / np.maximum(1.0, e0 / PURSUIT_E_HUB_M)
        wv = prm.w_vel * u * seg * trk if (capture or self.mode == STATUS_FOLLOW) else np.zeros(S)
        swt, swv = np.sqrt(wt)[:, None], np.sqrt(wv)[:, None]
        vals: Dict[str, np.ndarray] = {
            "d1": seg[:, None], "d2": 0.5 * seg[:, None] ** 2, "d3": seg[:, None] ** 3 / 6.0,
            "dm1": 0.5 * seg[:, None], "dm2": seg[:, None] ** 2 / 8.0,
            "p0": self.p0, "v0": self.v0, "a0": self.a0, "D": D, "Tz": np.full(S, self.tanb * G),
            "Dt": D + np.array([0.0, 0.0, G]), "Tn": np.array(self.thr),
            "vcap": vcap, "ulo": ulo, "uhi": uhi,
            "vzlo": np.array(-prm.vz_dn_max_mps * prm.plan_margin), "vzhi": np.array(prm.vz_up_max_mps * prm.plan_margin),
            "azlo": np.array(-prm.az_dn_max_mps2 * prm.plan_margin), "azhi": np.array(prm.az_up_max_mps2 * prm.plan_margin),
            "ah": np.array(self.ahmax), "jm": np.array(self.jmax), "tanb": np.array(self.tanb),
            "wsafe": np.array(prm.w_safe_slack),
            "sj": np.sqrt(prm.w_jerk * seg)[:, None] * np.ones((1, 3)),
            "swa": np.sqrt(prm.w_acc * seg)[:, None] * np.ones((1, 3)),
            "swt": swt * np.ones((1, 3)), "swv": swv * np.ones((1, 3)), "swtT": swt * Tn, "swvV": swv * Tvn,
        }
        if capture:
            vals["Tp"], vals["Tv"] = Tn[self.K - 1], achievable_velocity(Tvn[self.K - 1], prm)
            ta_c = np.asarray(self.tgt.Tddot(ta[self.K - 1:self.K]))[0]
            amax = min(self.ahmax, prm.az_dn_max_mps2 * prm.plan_margin)
            vals["Ta"] = ta_c * min(1.0, 0.5 * amax / max(float(np.linalg.norm(ta_c)), 1e-9))   # Clamp noisy spline acceleration
        # FOV half-spaces with frozen camera normals shrunk by the k * sigma uncertainty support function
        cam = math.radians(prm.cam_tilt_deg)
        ux, uy, uz = camera_axes(ag, D, yawg, cam, **mount_kw(prm))
        th = math.tan(math.radians(0.5 * prm.fov_h_deg - prm.fov_margin_deg))
        tv = math.tan(math.radians(0.5 * prm.fov_v_deg - prm.fov_margin_deg))
        faces = [(th * ux - uy) / math.hypot(1, th), (th * ux + uy) / math.hypot(1, th),
                 (tv * ux - uz) / math.hypot(1, tv), (tv * ux + uz) / math.hypot(1, tv)]
        act = ti >= (fov_from if fov_from is not None else 1e18)
        vals["wfov"] = (prm.w_fov_slack * u * seg / max(self.H / self.S, 1e-9))[:, None] * np.ones((1, 4))
        for f, n in enumerate(faces):
            infl = np.minimum(prm.fov_sigma_k * np.sqrt(np.einsum("ik,ikl,il->i", n, Sig, n)), prm.fov_infl_cap_m)
            rhs = infl + prm.car_radius_m
            vals[f"NF{f}"] = -n * act[:, None]                                       # n . (c - p) - rhs + s >= 0
            vals[f"cF{f}"] = np.where(act, np.einsum("ij,ij->i", n, Cn) - rhs, 1.0)
        # Keep-out sphere linearized tangent planes for nodes near the target
        rel = pg - Cn
        dist = np.linalg.norm(rel, axis=1)
        ns = rel / np.maximum(dist, 1e-6)[:, None]
        act_s = (dist < 2.5 * prm.safe_dist_m) & use_safe
        vals["NS"] = ns * act_s[:, None]
        vals["cS"] = np.where(act_s, -np.einsum("ij,ij->i", ns, Cn) - prm.safe_dist_m, 1.0)
        vals.update(self._behind(ti, Tc, capture, Tvn, Cn))
        return vals

    def _behind_needed(self) -> bool:
        """Enable approach-from-behind only when flying opposite to or ahead of the target;
        when already behind and aligned, the extra window grid only delays rendezvous."""
        ta = np.array([self.t0 + self.tau])
        vc = np.asarray(self.tgt.Tdot(ta))[0]
        vh = math.hypot(vc[0], vc[1])
        if vh <= 1.0:
            return False
        h = np.array([vc[0] / vh, vc[1] / vh, 0.0])
        c = np.asarray(self.tgt.car(ta))[0]
        return float(h @ self.v0) < 0.0 or float(h @ (self.p0 - c)) > 0.0

    def _behind(self, ti, Tc, capture, Tvn, Cn) -> Dict[str, np.ndarray]:
        """Approach-from-behind constraint for nodes t in [T_c - w, T_c] (prm.approach_from_behind).
        Skips nodes before t_rev = 1.2 * max(0, -h_hat . v0) / a_h (minimum reversal time) so
        replanning mid-turnaround remains feasible instead of pushing the rendezvous back."""
        S, prm = ti.size, self.prm
        out = {k: np.zeros((S, 3)) for k in ("NBp", "NBv", "NBm", "NBa", "NBu")}
        out["cBp"] = np.zeros(S)
        if not (self.behind_on and capture and Tc is not None):
            return out
        vh = np.hypot(Tvn[:, 0], Tvn[:, 1])
        h = np.zeros((S, 3))
        ok = vh > 1.0                                              # near-stationary target: "behind" is undefined
        h[ok, :2] = Tvn[ok, :2] / vh[ok, None]
        h0 = h[0] if ok[0] else h[np.argmax(ok)] if ok.any() else np.zeros(3)
        t_rev = 1.2 * max(0.0, -float(h0 @ self.v0)) / max(self.ahmax, 1e-6)
        seg = np.diff(np.concatenate([[0.0], ti]))
        t_lo = max(Tc - prm.behind_window_s, t_rev) - 1e-9
        act = ok & (ti >= t_lo) & (ti <= Tc + 1e-9)                # segment end nodes
        mid = act & (ti - seg >= t_lo)                             # segment midpoints inside the window
        out["NBp"] = -h * act[:, None]
        out["cBp"] = np.where(act, np.einsum("ij,ij->i", h, Cn), 0.0)
        out["NBv"] = h * act[:, None]
        out["NBm"] = h * mid[:, None]
        out["NBa"], out["NBu"] = out["NBm"] * 0.5 * seg[:, None], out["NBm"] * seg[:, None] ** 2 / 8.0
        return out

    def _solve(self, seg, Tc, capture, att, fov_from=None, use_safe=True, strict=False) -> Optional[_Sol]:
        prob = self.o._problem(seg.size, capture, self.K - 1)
        vals = self._values(seg, Tc, capture, att, fov_from, use_safe)
        self.n_solves += 1
        out = prob.solve(vals, self.o)
        if out is None:
            return None
        J, val, sfm, ssm, svm, sum_ = out
        if strict and (svm > self.tol_v or sum_ > self.tol_u):       # reject solutions feasible only via speed/altitude slack
            return None
        P, V, A = propagate(seg, self.p0, self.v0, self.a0, J)             # re-integrate from jerk for exact kinematic consistency
        return _Sol(seg, J, P, V, A, val, sfm, ssm, Tc if capture else None, capture)

    def _att_from(self, sol: _Sol):
        """Freeze (p, v, a, yaw) at the S nodes of a solution."""
        seg = sol.seg
        ti = np.cumsum(seg)
        ta = self._abs(ti)
        yaw = yaw_sequence(ti, sol.P[1:], self.tgt.car(ta), self.tgt.psi(ta), self.yaw0, math.radians(self.prm.yaw_rate_max_dps))
        return sol.P[1:], sol.V[1:], sol.A[1:], yaw

    def _att_guess(self, seg, Tend):
        ti = np.cumsum(seg)
        p, v, a = self._guess(ti, Tend)
        ta = self._abs(ti)
        yaw = yaw_sequence(ti, p, self.tgt.car(ta), self.tgt.psi(ta), self.yaw0, math.radians(self.prm.yaw_rate_max_dps))
        return p, v, a, yaw

    def _grid(self, Tc: Optional[float]) -> np.ndarray:
        if Tc is None:
            return np.full(self.S, self.H / self.S)
        w = self.prm.behind_window_s
        if self.behind_on and self.K >= 4 and w > 0 and Tc > w + 0.5:
            # Place a node exactly at T_c - w and split the behind-window into BEHIND_SEGS equal segments
            k1 = self.K - BEHIND_SEGS
            nodes = 0.5 * (Tc - w) * (1.0 - np.cos(np.pi * np.arange(k1 + 1) / k1)) if self.prm.approach_grid == "cosine" \
                else np.linspace(0.0, Tc - w, k1 + 1)
            app = np.concatenate([np.diff(nodes), np.full(BEHIND_SEGS, w / BEHIND_SEGS)])
        elif self.prm.approach_grid == "cosine":
            # Cosine grid t_k = T_c*(1 - cos(pi*k/K))/2: fine segments at start/end, coarse in cruise
            nodes = 0.5 * Tc * (1.0 - np.cos(np.pi * np.arange(self.K + 1) / self.K))
            app = np.diff(nodes)
        else:
            app = np.full(self.K, Tc / self.K)
        return np.concatenate([app, np.full(self.M, (self.H - Tc) / self.M)])

    # ------------------------------------------------------------- T_c search
    def _try(self, Tc: float) -> Optional[_Sol]:
        """Try capture at T_c (without FOV) to check feasibility and compare cost."""
        key = round(Tc, 6)
        if key not in self.cache:
            seg = self._grid(Tc)
            self.cache[key] = self._solve(seg, Tc, True, self._att_guess(seg, Tc), fov_from=None, strict=True)
        return self.cache[key]

    def _search(self) -> Optional[Tuple[float, _Sol]]:
        prm = self.prm
        # the rendezvous must lie INSIDE the prediction table (after it the target is only a constant-velocity extrapolation)
        t_hi = min(self.H - prm.min_follow_s, self.tgt.t_hi - self.t0 - self.tau)
        t_min = max(1.0, 2.0 * self.H / self.S)
        hint = self.tc_hint
        if hint is not None and prm.approach_objective == "min_time" and WARM_TC_MIN_S <= hint <= t_hi and self._try(hint) is not None:
            # The previous rendezvous is still feasible. Cold search would cost ~10 SOCPs and, worse, cannot return T_c < t_min
            # (≈ 2 s), which used to push the rendezvous LATER during the last seconds of the approach.
            lo_w = hint - WARM_WINDOW_S
            if lo_w < WARM_TC_MIN_S or self._try(lo_w) is None:
                T_c = hint
                if lo_w >= WARM_TC_MIN_S:
                    a, b = lo_w, hint
                    for _ in range(WARM_BISECT_ITERS):
                        m = 0.5 * (a + b)
                        if self._try(m) is not None:
                            b = m
                        else:
                            a = m
                    T_c = min(b + prm.time_margin_s, hint)          # never later than what was already promised
                    if self._try(T_c) is None:
                        T_c = hint
                self.warm = True
                return T_c, self._try(T_c)
            if lo_w <= t_min:                                        # clearly earlier is possible but below the cold-search floor
                self.warm = True
                return lo_w, self._try(lo_w)
            t_hi = lo_w                                              # an earlier rendezvous exists: cold search below the hint
        if t_hi <= t_min:
            return None
        ts = np.linspace(t_min, t_hi, 80)
        reach = self._reachable(ts)                                                   # necessary condition (horizontal and vertical)
        if not reach.any():
            return None
        lo = float(ts[np.argmax(reach)])
        # Feasibility is nearly monotonic in T_c; test upper bound first to reject unreachable targets cheaply
        if self._try(t_hi) is None:
            for frac in (0.5, 0.75):                               # guard against non-monotonicity (e.g. sharp target turn)
                if self._try(lo + frac * (t_hi - lo)) is not None:
                    t_hi = lo + frac * (t_hi - lo)
                    break
            else:
                return None
        if self._try(lo) is not None:
            a, b = None, lo
        else:
            a, b = lo, t_hi
            for _ in range(prm.tc_bisect_iters):                  # continuous bisection on T_c
                m = 0.5 * (a + b)
                if self._try(m) is not None:
                    b = m
                else:
                    a = m
        T_min = b
        obj = prm.approach_objective
        if obj == "min_time":
            T_c = min(T_min + prm.time_margin_s, t_hi)
            if self._try(T_c) is None:
                T_c = T_min
            return T_c, self._try(T_c)
        # blend / min_energy: golden-section search on J(T) + lambda*T over [T_min, T_min + window]
        s_min = self._try(T_min)
        lam = 0.0 if obj == "min_energy" else prm.time_weight_rel * s_min.value / max(T_min, 1e-3)
        hi = min(T_min + prm.time_window_s, t_hi)

        def f_(T: float) -> float:
            s = self._try(T)
            return math.inf if s is None else s.value + lam * T

        gr = 0.5 * (math.sqrt(5) - 1)
        lo_, hi_ = T_min, hi
        c, d = hi_ - gr * (hi_ - lo_), lo_ + gr * (hi_ - lo_)
        fc, fd = f_(c), f_(d)
        for _ in range(4):
            if fc < fd:
                hi_, d, fd = d, c, fc
                c = hi_ - gr * (hi_ - lo_)
                fc = f_(c)
            else:
                lo_, c, fc = c, d, fd
                d = lo_ + gr * (hi_ - lo_)
                fd = f_(d)
        cands = {T: f_(T) for T in list(self.cache) if self.cache[T] is not None and T_min - 1e-6 <= T <= hi + 1e-6}
        T_c = min(cands, key=cands.get)
        return float(T_c), self.cache[T_c]

    @staticmethod
    def _reach(ts: np.ndarray, v0: float, vcap: float, acc: float) -> np.ndarray:
        """Maximum distance covered in time ts: accelerate at `acc` from v0 to vcap then hold."""
        v0 = min(v0, vcap)
        t_acc = max(vcap - v0, 0.0) / max(acc, 1e-9)
        return np.where(ts < t_acc, v0 * ts + 0.5 * acc * ts ** 2,
                        v0 * t_acc + 0.5 * acc * t_acc ** 2 + vcap * (ts - t_acc))

    def _reachable(self, ts: np.ndarray, slack_m: float = 1.0) -> np.ndarray:
        """Necessary condition to reach T(t_0 + tau + s) at time s: sufficient horizontal
        (a_h, v_max) and vertical (a_z, v_z for required climb/descent) reach."""
        prm, m = self.prm, self.prm.plan_margin
        T = self.tgt.T(self._abs(ts))
        dh = np.linalg.norm(T[:, :2] - self.p0[:2], axis=1)
        dz = T[:, 2] - self.p0[2]
        vh0 = float(np.linalg.norm(self.v0[:2]))
        up = dz >= 0
        rh = self._reach(ts, vh0, self.vmax, self.ahmax)
        r_up = self._reach(ts, max(self.v0[2], 0.0), m * prm.vz_up_max_mps, m * prm.az_up_max_mps2)
        r_dn = self._reach(ts, max(-self.v0[2], 0.0), m * prm.vz_dn_max_mps, m * prm.az_dn_max_mps2)
        rz = np.where(up, r_up, r_dn)
        return (dh <= rh + slack_m) & (np.abs(dz) <= rz + slack_m)

    def _search_extended(self) -> Optional[Tuple[float, _Sol]]:
        """When capture fails within horizon_s, extend the horizon from the horizontal/vertical
        reach lower bound and search again so distant targets still get a min-time plan."""
        prm = self.prm
        H_max = min(prm.max_capture_horizon_s, self.tgt.t_hi - self.t0 - self.tau)
        if H_max <= self.H + 1e-6:
            return None
        ts = np.arange(0.5, H_max, 0.25)
        ok = np.nonzero(self._reachable(ts, slack_m=0.0))[0]
        if ok.size == 0:
            return None
        t_lb = float(ts[ok[0]])
        H_new = min(H_max, 1.5 * t_lb + prm.min_follow_s + 2.0)       # velocity matching + braking typically adds ~20-40%
        if H_new <= self.H + 1e-6:
            return None
        self.H = H_new
        self.cache.clear()
        return self._search()

    # ------------------------------------------------------------- SCP
    def _scp(self, seg, Tc, capture, sol0: Optional[_Sol], fov_from, verify: bool = False) -> Optional[_Sol]:
        """Successive convexification from `sol0` (or from the Hermite guess). verify=True: the re-linearised problem (drag and
        attitude frozen from the previous SOLUTION instead of the guess) must itself be feasible without speed/altitude slack;
        if its first solve fails the result is None, so the caller does not ship a plan that only exists for the guessed drag."""
        prm = self.prm
        att = self._att_from(sol0) if sol0 is not None else self._att_guess(seg, Tc if capture else self.H)
        best = sol0
        it = -1
        for it in range(prm.n_scp):
            new = self._solve(seg, Tc, capture, att, fov_from=fov_from, strict=verify)
            if new is None:
                if verify and it == 0:
                    self.scp_iters = 1
                    return None
                break
            conv = best is not None and float(np.max(np.abs(new.P - best.P))) < 0.15
            best = new
            att = self._att_from(new)
            if conv:
                break
        self.scp_iters = it + 1
        return best

    # ------------------------------------------------------------- orchestration
    def run(self) -> PlanTable:
        prm, t_start = self.prm, time.perf_counter()
        d0 = float(np.linalg.norm(self.tgt.T(self._abs(0.0)) - self.p0))
        dv0 = float(np.linalg.norm(achievable_velocity(self.tgt.Tdot(self._abs(0.0)), prm) - self.v0))
        self.mode, sol, Tc = STATUS_OK, None, None
        self.scp_iters = 0
        self.verified = True
        if (d0 < prm.capture_pos_tol_m and dv0 < prm.capture_vel_tol_mps) or \
                (self.tc_hint is not None and self.tc_hint < WARM_TC_MIN_S):       # (almost) at the rendezvous: track
            self.mode = STATUS_FOLLOW
        else:
            found = self._search()
            if found is None and prm.max_capture_horizon_s > self.H:
                found = self._search_extended()
            if found is None:
                self.mode = STATUS_PURSUIT
            else:
                Tc, sol0 = found
        if self.mode == STATUS_OK:
            # T_c was found with drag/attitude frozen from a GUESS. Re-linearise around the solution; if that is infeasible the
            # rendezvous was too optimistic -> move it slightly later instead of returning the unverified solution.
            tc_max = min(self.H - prm.min_follow_s, self.tgt.t_hi - self.t0 - self.tau)
            for bump in CAPTURE_BUMPS_S:
                Tc_b = Tc + bump
                s0 = sol0 if bump == 0.0 else (self._try(Tc_b) if Tc_b <= tc_max else None)
                if s0 is None:
                    continue
                sol = self._scp(self._grid(Tc_b), Tc_b, True, s0, fov_from=Tc_b - prm.fov_lead_s, verify=True)
                if sol is not None:
                    Tc = Tc_b
                    break
            self.verified = sol is not None
            if sol is None:                                   # last resort: the guess-based solution (flagged in info)
                sol = sol0
        elif self.mode == STATUS_FOLLOW:
            seg = self._grid(None)
            sol = self._scp(seg, None, False, None, fov_from=0.0)
        else:
            seg = self._grid(None)
            sol = self._scp(seg, None, False, None, fov_from=None)          # pursuit: skip FOV while target is distant
        if sol is None and self.mode != STATUS_BRAKE:                  # retry once with zero drag before falling back to brake
            self.prm = replace(prm, drag_per_m=0.0, drag_lin_per_s=0.0)
            seg = self._grid(None)
            self.mode = STATUS_PURSUIT if self.mode == STATUS_PURSUIT else STATUS_FOLLOW
            sol, Tc = self._scp(seg, None, False, None, fov_from=None), None
            self.mode = STATUS_PURSUIT
        if sol is None:
            return self._brake(t_start)
        return self._table(sol, Tc, t_start)

    # ------------------------------------------------------------- output table
    def _table(self, sol: _Sol, Tc: Optional[float], t_start: float) -> PlanTable:
        prm = self.prm
        n = int(round(self.H / prm.dt_s)) + 1
        trel = prm.dt_s * np.arange(n)
        p, v, a, j = sample(sol.seg, sol.P, sol.V, sol.A, sol.J, trel)
        ta = self._abs(trel)
        yaw = yaw_sequence(trel, p, self.tgt.car(ta), self.tgt.psi(ta), self.yaw0, math.radians(prm.yaw_rate_max_dps))
        yawu = np.unwrap(np.concatenate([[self.yaw0], yaw]))[1:]
        yaw_rate = np.gradient(yawu, trel)
        if self.mode == STATUS_OK:
            phase = np.where(trel < Tc - 1e-9, PHASE_APPROACH, PHASE_FOLLOW)
        elif self.mode == STATUS_FOLLOW:
            phase = np.full(n, PHASE_FOLLOW)
        else:
            phase = np.full(n, PHASE_APPROACH)
        info = dict(status=self.mode, T_c_s=Tc, t_capture_s=None if Tc is None else self.t0 + Tc, tau_s=self.tau,
                    solve_ms=1e3 * (time.perf_counter() - t_start), n_solves=self.n_solves, scp_iters=self.scp_iters,
                    fov_slack_m=sol.sf_max, safe_slack_m=sol.ss_max, objective=sol.value, jerk=j, yaw_rate_rad=yaw_rate,
                    seg_s=sol.seg.copy(), solver=self.o.solver, capture_verified=self.verified,
                    warm_start=self.warm)
        return PlanTable(t_s=self.t0 + trel, p_enu=p, v_enu=v, a_enu=a, yaw_rad=yaw, phase=phase, t_ref_s=self.t0,
                         planner=self.o.name, clock="SIM", info=info)

    def _brake(self, t_start: float) -> PlanTable:
        """Last-resort fallback: brake to hover at a = -a_max along velocity (no solver)."""
        prm = self.prm
        n = int(round(self.H / prm.dt_s)) + 1
        trel = prm.dt_s * np.arange(n)
        p, v, a = np.empty((n, 3)), np.empty((n, 3)), np.zeros((n, 3))
        sp = float(np.linalg.norm(self.v0))
        dirv = self.v0 / sp if sp > 1e-6 else np.zeros(3)
        ab = min(self.ahmax, prm.az_up_max_mps2)
        tstop = sp / ab if ab > 0 else 0.0
        for i, t in enumerate(trel):
            tt = min(t, tstop)
            p[i] = self.p0 + dirv * (sp * tt - 0.5 * ab * tt * tt)
            v[i] = dirv * max(sp - ab * tt, 0.0)
            a[i] = -dirv * ab if t < tstop else 0.0
        info = dict(status=STATUS_BRAKE, T_c_s=None, t_capture_s=None, tau_s=self.tau, solve_ms=1e3 * (time.perf_counter() - t_start),
                    n_solves=self.n_solves, scp_iters=0, fov_slack_m=math.nan, safe_slack_m=math.nan, objective=math.nan,
                    jerk=np.zeros((n, 3)), yaw_rate_rad=np.zeros(n), seg_s=np.array([self.H]))
        return PlanTable(t_s=self.t0 + trel, p_enu=p, v_enu=v, a_enu=a, yaw_rad=np.full(n, self.yaw0),
                         phase=np.full(n, PHASE_APPROACH), t_ref_s=self.t0, planner=self.o.name, clock="SIM", info=info)


# =====================================================================================================================
# Public API
# =====================================================================================================================
class SocpPlanner(Planner):
    """Min-jerk SOCP planner. Maintains DPP problem cache and the last capture plan
    (reused via `_keep_capture` if a subsequent solve becomes infeasible)."""

    name = "socp-min-jerk"

    def __init__(self, solver: Optional[str] = None) -> None:
        """solver: 'auto' (default, or DRONE_CHASE_SOLVER env var), 'MOSEK', 'CLARABEL', etc."""
        import os
        self._probs: Dict[Tuple[int, bool, int], _SocpProblem] = {}
        self._last_capture: Optional[Tuple[PlanTable, np.ndarray, PlannerParams]] = None
        want = (solver or os.environ.get(SOLVER_ENV, "auto")).upper()
        installed = cp.installed_solvers()
        self.solver_note = ""
        if want == "AUTO":
            self.solver = "MOSEK" if "MOSEK" in installed else FALLBACK_SOLVER
        elif want in installed:
            self.solver = want
        else:
            self.solver = FALLBACK_SOLVER
            self.solver_note = f"{want} not installed -> {FALLBACK_SOLVER}"

    def _disable(self, solver: str, err: Exception) -> None:
        """Disable a failing solver (e.g. unlicensed MOSEK) for subsequent calls and record the reason."""
        msg = str(err).splitlines()[0][:120]
        self.solver_note = f"{solver} unavailable ({msg}) -> {FALLBACK_SOLVER}"
        self.solver = FALLBACK_SOLVER

    def solver_status(self) -> str:
        """Short status string for the GUI: active solver and fallback reason if any."""
        return self.solver + (f"   [{self.solver_note}]" if self.solver_note else "")

    def _problem(self, S: int, capture: bool, kc: int) -> _SocpProblem:
        key = (S, capture, kc)
        if key not in self._probs:
            self._probs[key] = _SocpProblem(S, capture, kc)
        return self._probs[key]

    def warmup(self, prm: Optional[PlannerParams] = None) -> None:
        """Pre-compile DPP problems (~0.3-1 s); call at startup outside the control loop."""
        prm = prm or PlannerParams()
        S = prm.n_app + prm.n_fol
        for cap in (True, False):
            self._problem(S, cap, prm.n_app - 1)
            if prm.approach_from_behind:                 # _Run adds BEHIND_SEGS segments for the behind-window
                self._problem(S + BEHIND_SEGS, cap, prm.n_app + BEHIND_SEGS - 1)

    def plan(self, drone: DroneState, car: ENUPrediction, car0: CarState, prm: PlannerParams) -> PlanTable:
        run = _Run(self, drone, car, car0, prm)
        run.tc_hint = self._capture_hint(run, prm)
        try:
            plan = run.run()
        except (cp.error.SolverError, np.linalg.LinAlgError, FloatingPointError):
            plan = run._brake(time.perf_counter())
        status = plan.info.get("status")
        if status == STATUS_OK:
            self._last_capture = (plan, self._capture_point(run, plan), prm)
        elif status in (STATUS_PURSUIT, STATUS_BRAKE):
            kept = self._keep_capture(drone, run, plan, prm)
            if kept is not None:
                return kept
            self._last_capture = None
        else:
            self._last_capture = None
        return plan

    def _capture_hint(self, run: "_Run", prm: PlannerParams) -> Optional[float]:
        """Time left until the rendezvous of the last capture plan, if it is still meaningful: same parameters, rendezvous in
        the future and the prediction unchanged there (frozen table after "Let's go"). None otherwise (cold search)."""
        if self._last_capture is None:
            return None
        old, cp_old, prm_old = self._last_capture
        tc = old.info.get("t_capture_s")
        if prm_old != prm or tc is None or tc <= run.t0 or run.t0 <= old.t_s[0] + 1e-9:   # same instant again: plan from scratch
            return None                                                                     # (identical inputs -> identical plan)
        if np.linalg.norm(self._capture_point(run, old) - cp_old) > KEEP_POS_TOL_M:
            return None
        return float(tc - run.t0)

    @staticmethod
    def _capture_point(run: "_Run", plan: PlanTable) -> np.ndarray:
        """Predicted follow point at `plan`'s capture time (used to detect prediction changes)."""
        return np.asarray(run.tgt.T(np.array([plan.info["t_capture_s"] + run.tau])))[0]

    def _keep_capture(self, drone: DroneState, run: "_Run", new: PlanTable, prm: PlannerParams) -> Optional[PlanTable]:
        """Reuse the previous capture plan when a fresh solve finds no T_c but the old plan is
        still valid (unchanged prediction, before capture time, and drone within tracking tolerance)."""
        if self._last_capture is None:
            return None
        old, cp_old, prm_old = self._last_capture
        t = float(drone.t_s)
        tc = old.info.get("t_capture_s")
        if prm_old != prm or tc is None or t >= tc or t < old.t_s[0] or t > old.t_s[-1]:
            return None
        if np.linalg.norm(self._capture_point(run, old) - cp_old) > KEEP_POS_TOL_M:      # prediction changed
            return None
        p, v, _ = old.at(t)
        if np.linalg.norm(p - drone.p_enu) > KEEP_POS_TOL_M or np.linalg.norm(v - drone.v_enu) > KEEP_VEL_TOL_MPS:
            return None
        info = dict(old.info)
        info.update(kept_previous=True, solve_ms=new.info.get("solve_ms", 0.0), n_solves=new.info.get("n_solves"),
                    T_c_s=tc - t)
        return replace(old, info=info)


# ---------------------------------------------------------------------------------------------------------------------
def constraint_report(plan: PlanTable, prm: PlannerParams, car_p: np.ndarray) -> Dict[str, float]:
    """Check nominal constraint violations (not reduced by plan_margin) over the 0.1 s table.
    `car_p` (n, 3): target position at each row's physical time (shifted by tau for setpoints)."""
    v, a, p = plan.v_enu, plan.a_enu, plan.p_enu
    vh, ah = np.hypot(v[:, 0], v[:, 1]), np.hypot(a[:, 0], a[:, 1])
    jerk = np.linalg.norm(np.diff(a, axis=0) / np.diff(plan.t_s)[:, None], axis=1)
    d = drag_accel(v, prm.drag_per_m, prm.drag_lin_per_s)
    f = a + d + np.array([0, 0, G])
    tilt = np.degrees(np.arccos(np.clip(f[:, 2] / np.linalg.norm(f, axis=1), -1, 1)))
    dist = np.linalg.norm(p - car_p, axis=1)
    clear = p[:, 2] - car_p[:, 2]
    m = camera_margins(p, v, a, plan.yaw_rad, car_p, prm)
    yr = np.abs(np.gradient(np.unwrap(plan.yaw_rad), plan.t_s))
    return dict(
        v_h_max=float(vh.max()), v_h_viol=float(max(0.0, vh.max() - prm.v_max_mps)),
        a_h_max=float(ah.max()), a_h_viol=float(max(0.0, ah.max() - prm.a_max_mps2)),
        vz_viol=float(max(0.0, v[:, 2].max() - prm.vz_up_max_mps, -v[:, 2].min() - prm.vz_dn_max_mps)),
        jerk_max=float(jerk.max()), jerk_rms=float(np.sqrt(np.mean(jerk ** 2))),
        tilt_max_deg=float(tilt.max()), tilt_viol_deg=float(max(0.0, tilt.max() - prm.tilt_max_deg)),
        thrust_max_mps2=float(np.linalg.norm(f, axis=1).max()),
        thrust_viol_mps2=float(max(0.0, np.linalg.norm(f, axis=1).max() - prm.thrust_acc_max_mps2)) if prm.thrust_acc_max_mps2 > 0 else 0.0,
        clear_viol_m=float(max(0.0, prm.min_clear_over_car_m - clear.min())),
        min_dist_m=float(dist.min()), safe_viol_m=float(max(0.0, prm.safe_dist_m - dist.min())),
        fov_margin_min_deg=float(m.min()), frac_in_fov=float(np.mean(m >= 0.0)),
        yaw_rate_max_dps=float(np.degrees(yr.max())))


def guided_stream(plan: PlanTable, frame=None, rate_hz: float = 25.0) -> Dict[str, np.ndarray]:
    """Resample the 0.1 s table to a 20-30 Hz stream for SET_POSITION_TARGET_*: cubic Hermite p,
    v, a, yaw, yaw_rate. With `frame` (GeoFrame), adds geodetic, NED, and bearing fields."""
    t = np.arange(plan.t_s[0], plan.t_s[-1] + 1e-9, 1.0 / rate_hz)
    sp = CubicHermiteSpline(plan.t_s, plan.p_enu, plan.v_enu, axis=0)
    p, v = sp(t), sp(t, 1)
    a = np.column_stack([np.interp(t, plan.t_s, plan.a_enu[:, i]) for i in range(3)])
    yaw_u = np.interp(t, plan.t_s, np.unwrap(plan.yaw_rad))
    out = dict(t_s=t, p_enu=p, v_enu=v, a_enu=a, yaw_rad=wrap_pi(yaw_u), yaw_rate_rad=np.gradient(yaw_u, t))
    if frame is not None:
        lat, lon, alt = frame.enu_to_geodetic(p)
        out.update(lat_deg=lat, lon_deg=lon, alt_amsl_m=alt, v_ned=frame.vel_enu_to_ned(v, lat, lon),
                   a_ned=frame.vel_enu_to_ned(a, lat, lon), yaw_bearing_rad=yaw_enu_to_bearing(out["yaw_rad"]))
    return out
