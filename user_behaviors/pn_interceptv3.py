from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from core.behavior import BehaviorContext, LastPhase
from core.camera_mount import mount_kw
from core.geo import wrap_pi
from core.planner_api import PHASE_FOLLOW, PlanTable
from core.visual import bbox_center_angles, pixel_ray_enu


# =============================================================================
# 1. Configuration
# =============================================================================

@dataclass(frozen=True)
class PNInterceptConfig:
    # ---- 3D PN + Axial Closing Guidance
    n_pn: float = 3.2                 # Proportional navigation constant N
    k_close: float = 1.4              # 1/s: axial closing speed gain along LOS
    k_xy_align: float = 2.0           # 1/s: lateral collision-cone velocity alignment gain (zeroes v_rel_perp XY)
    k_z_align: float = 2.5            # 1/s: vertical collision-cone velocity alignment gain (counters FC Z-lag)
    a_align_max: float = 8.0          # m/s^2: clamp on collision-cone alignment acceleration
    v_close_des: float = 20.0         # m/s: desired closing velocity along LOS (V_c)
    v_c_min_pn: float = 5.0           # m/s: minimum V_c floor used in PN gain
    v_c_max: float = 35.0             # m/s: V_c ceiling to limit noise amplification
    alpha_vc_vis: float = 0.25        # optical V_c fusion weight (0..1) when ctx.target_now exists

    # ---- Camera lever-arm & vertical aim-point compensation (ENU / body FLU)
    # In ksisr_fixed_cam/model.sdf, cam_link sits at (+0.09, 0, 0) in base_link FLU.
    # At 66 deg nose-down pitch, cam_link hangs 8.2 cm below CG, creating upward parallax & spurious
    # upward LOS rate if uncompensated. aim_z_bias_m shifts the CG aim point slightly down into target core.
    cam_offset_body_m: tuple = (0.09, 0.0, 0.0)
    aim_z_bias_m: float = 0.0         # m: optional ENU Z aim bias (0.0 = pure physical cam_link->CG compensation)
    lever_arm_min_range_m: float = 1.5
    k_calib_samples: int = 7          # initial frames for robust median K = h * r calibration

    # ---- Kinematic limits (further clamped by ctx.prm)
    v_max: float = 40.0               # m/s: max 3D speed (<= prm.v_max_mps)
    a_max: float = 20.0               # m/s^2: max 3D accel (<= prm.a_max_mps2)
    vz_max: float = 12.0              # m/s: max vertical speed
    az_max: float = 16.0              # m/s^2: max vertical accel

    # ---- Yaw control (with integral term to remove ~3 deg FC static yaw bias on Gazebo)
    k_yaw: float = 2.0                # 1/s
    k_yaw_i: float = 0.25             # 1/s
    yaw_i_max_deg: float = 10.0       # deg

    # ---- Kalman Filter (Inertial LOS + log-height) with glint-adaptive noise
    kf_sigma_a_los: float = 0.6       # rad/s^2: LOS angular acceleration process noise
    kf_sigma_z_los: float = 0.025     # rad: baseline LOS measurement noise (~1.4 deg)
    kf_glint_gain: float = 0.15       # rad / bbox_frac: noise inflation proportional to bbox size
    kf_sigma_a_lnh: float = 2.5       # 1/s^2: process noise for ln(h)
    kf_sigma_z_lnh: float = 0.06      # measurement noise for ln(h)
    kf_gate_chi2_los: float = 13.82   # Chi-square 3 DOF (p ~ 0.997) outlier gate
    kf_max_pred_s: float = 0.15       # s: max open-loop KF prediction lead

    # ---- Active Center-Lock Coast (LOCKED_COAST) at close range
    lock_w_thresh: float = 0.12       # 12% frame width (~3.5-4.0 m) so PN corrects Z/Y down to close range
    lock_center_deg: float = 4.5      # deg: bbox center within +/-4.5 deg horizontally and vertically
    lock_hold_s: float = 0.05         # s: continuous confirmation (~2 frames) before locking
    close_lock_range_m: float = 3.2   # m: force LOCKED_COAST below this slant range to punch through CPA
    lock_coast_min_s: float = 0.45    # s: minimum coast duration to guarantee full punch-through past CPA
    lock_coast_max_s: float = 1.50    # s: maximum coast duration
    lock_coast_margin_s: float = 0.40 # s: extra punch-through margin past predicted CPA before braking

    # ---- Dropout handling & Blind Coast fallback
    lost_after_s: float = 0.10        # s: close-range dropout threshold -> BLIND_COAST
    far_lost_hold_s: float = 0.40     # s: far-range KF predict-only tolerance before dropping to hold
    blind_h_thresh: float = 0.20      # bbox height / H threshold for close-range BLIND_COAST
    blind_tgo_s: float = 0.50         # s: optical t_go threshold for close-range BLIND_COAST
    blind_range_m: float = 6.0        # m: slant range threshold for close-range BLIND_COAST
    coast_lead_s: float = 0.04        # s: lead acceleration compensation when ctx.target_now is None
    hit_range_m: float = 0.8          # m: reference proximity threshold (kept for config compatibility)
    finish_after_coast: bool = True   # True -> done() returns True after coast completes -> brake + hover

    # ---- PlanTable rollout
    plan_period_s: float = 0.05       # 20 Hz (+ immediate replan on new detection)
    horizon_s: float = 1.5            # s
    dt_s: float = 0.05                # s: PlanTable integration step
    tau_a_decay: float = 0.40         # s: PN acceleration decay constant along rollout horizon
    tau_v_hold: float = 0.25          # s: velocity smoothing time constant in coast/hold


# =============================================================================
# 2. Kalman filter for inertial LOS (ENU) and bbox log-scale
# =============================================================================

class InertialLOSKalmanFilter:
    """Decoupled Kalman filter for inertial LOS [u, du] and bbox log-height [ln(h), d(ln h)/dt] with glint-adaptive noise."""

    def __init__(self, cfg: PNInterceptConfig) -> None:
        self.cfg = cfg
        self.initialized = False
        self.t_last: float = 0.0
        self._gate_rejects: int = 0

        self.x_los = np.zeros(6, dtype=np.float64)
        self.P_los = np.eye(6, dtype=np.float64)
        self.H_los = np.hstack([np.eye(3), np.zeros((3, 3))])

        self.x_s = np.zeros(2, dtype=np.float64)
        self.P_s = np.eye(2, dtype=np.float64)
        self.H_s = np.array([[1.0, 0.0]], dtype=np.float64)
        self.R_s = np.array([[cfg.kf_sigma_z_lnh ** 2]], dtype=np.float64)

    def reset(self) -> None:
        self.initialized = False
        self._gate_rejects = 0

    @staticmethod
    def _F_block(dt: float, dim: int) -> np.ndarray:
        F = np.eye(2 * dim, dtype=np.float64)
        F[:dim, dim:] = np.eye(dim) * dt
        return F

    @staticmethod
    def _Q_block(dt: float, dim: int, sigma_a: float) -> np.ndarray:
        q = sigma_a * sigma_a
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        I = np.eye(dim, dtype=np.float64)
        return np.block([
            [0.25 * dt4 * q * I, 0.5 * dt3 * q * I],
            [0.5 * dt3 * q * I,        dt2 * q * I],
        ])

    def update(self, u_meas: np.ndarray, h_meas: float, w_meas: float, t: float) -> bool:
        u_norm = float(np.linalg.norm(u_meas))
        if u_norm < 1e-6 or h_meas <= 1e-5:
            return False
        u_z = np.asarray(u_meas, dtype=np.float64) / u_norm
        s_z = math.log(h_meas)

        if not self.initialized:
            self.x_los[:3] = u_z
            self.x_los[3:] = 0.0
            self.P_los = np.diag([0.01, 0.01, 0.01, 0.3, 0.3, 0.3])
            self.x_s[:] = [s_z, 0.0]
            self.P_s = np.diag([0.05, 1.0])
            self.t_last = t
            self.initialized = True
            return True

        dt = t - self.t_last
        if dt <= 1e-4:
            return False
        if dt > 1.0:
            self.reset()
            return self.update(u_z, h_meas, w_meas, t)

        # ---- 1. Predict & Update 3D LOS with bbox-size-adaptive measurement noise
        sigma_z = self.cfg.kf_sigma_z_los + self.cfg.kf_glint_gain * max(h_meas, w_meas)
        R_los_eff = np.eye(3, dtype=np.float64) * (sigma_z ** 2)

        F_l = self._F_block(dt, 3)
        Q_l = self._Q_block(dt, 3, self.cfg.kf_sigma_a_los)
        x_lp = F_l @ self.x_los
        P_lp = F_l @ self.P_los @ F_l.T + Q_l

        y_l = u_z - self.H_los @ x_lp
        S_l = self.H_los @ P_lp @ self.H_los.T + R_los_eff
        S_l_inv = np.linalg.inv(S_l)
        d2 = float(y_l.T @ S_l_inv @ y_l)
        if d2 > self.cfg.kf_gate_chi2_los:
            self._gate_rejects += 1
            if self._gate_rejects >= 5:
                # Escape path: consecutive rejections mean the target maneuvered past the gate -> re-init
                self.reset()
                return self.update(u_z, h_meas, w_meas, t)
            return False
        self._gate_rejects = 0

        K_l = P_lp @ self.H_los.T @ S_l_inv
        x_lu = x_lp + K_l @ y_l
        I_KH = np.eye(6) - K_l @ self.H_los
        self.P_los = I_KH @ P_lp @ I_KH.T + K_l @ R_los_eff @ K_l.T

        # Re-project onto unit sphere S^2 and tangent plane (du orthogonal to u)
        u_hat = x_lu[:3]
        un = float(np.linalg.norm(u_hat))
        if un > 1e-6:
            u_hat = u_hat / un
        du_hat = x_lu[3:] - float(np.dot(x_lu[3:], u_hat)) * u_hat
        self.x_los[:3] = u_hat
        self.x_los[3:] = du_hat

        # ---- 2. Predict & Update log(h)
        F_s = self._F_block(dt, 1)
        Q_s = self._Q_block(dt, 1, self.cfg.kf_sigma_a_lnh)
        x_sp = F_s @ self.x_s
        P_sp = F_s @ self.P_s @ F_s.T + Q_s

        y_s = np.array([s_z - x_sp[0]], dtype=np.float64)
        S_s = P_sp[0, 0] + self.R_s[0, 0]
        K_s = (P_sp[:, 0:1]) / S_s
        self.x_s = x_sp + (K_s @ y_s).ravel()
        I_KH_s = np.eye(2) - K_s @ self.H_s
        self.P_s = I_KH_s @ P_sp @ I_KH_s.T + K_s @ self.R_s @ K_s.T

        self.t_last = t
        return True

    def predict_at(self, t_query: float):
        """Predict forward to t_query for latency compensation; return (u_hat, du_hat, h_hat, lnh_rate)."""
        dt = float(np.clip(t_query - self.t_last, 0.0, self.cfg.kf_max_pred_s))
        u_p = self.x_los[:3] + self.x_los[3:] * dt
        un = float(np.linalg.norm(u_p))
        u_hat = u_p / un if un > 1e-6 else self.x_los[:3].copy()
        du_hat = self.x_los[3:] - float(np.dot(self.x_los[3:], u_hat)) * u_hat

        s_p = self.x_s[0] + self.x_s[1] * dt
        h_hat = math.exp(float(np.clip(s_p, -9.0, 2.0)))
        lnh_rate = float(self.x_s[1])
        return u_hat, du_hat, h_hat, lnh_rate


# =============================================================================
# 3. PN intercept with center-lock coast (LastPhase)
# =============================================================================

class PNIntercept(LastPhase):
    implemented = True

    def __init__(self, cfg: Optional[PNInterceptConfig] = None) -> None:
        self.cfg = cfg or PNInterceptConfig()
        self.plan_period_s = self.cfg.plan_period_s
        self.kf = InertialLOSKalmanFilter(self.cfg)

        self.K: Optional[float] = None          # h * r_slant (m) calibrated from median of early frames
        self._k_samples: List[float] = []
        self.t_bbox: Optional[float] = None
        self.h = math.nan                       # Bbox height / H
        self.w = math.nan                       # Bbox width / W
        self.r_slant = math.nan                 # Estimated 3D slant range (m)
        self.rho = math.nan                     # Horizontal range (m)
        self.t_go = math.nan                    # Optical time-to-go (s)
        self.v_c = 0.0                          # Closing speed (m/s)
        self.los_rate_dps = 0.0                 # LOS angular rate (deg/s)
        self.a_pn_mag = 0.0                     # PN acceleration magnitude (m/s^2)

        self.u_last = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.a_cmd_last = np.zeros(3, dtype=np.float64)
        self.yaw_goal: Optional[float] = None
        self.yaw_i = 0.0
        self.ax = self.ay = math.nan            # Bbox center offset angles (rad)

        # Modes: acquire | pn_track | locked_coast | blind_coast | hold | done
        self.mode = "acquire"
        self._done = False
        self._t_lock_cond: Optional[float] = None   # Timestamp when lock conditions first held
        self._coast_start_t: Optional[float] = None
        self._coast_dur_s: float = self.cfg.lock_coast_min_s
        self._coast_v_ref = np.zeros(3, dtype=np.float64)
        self._coast_yaw_hold = 0.0

        self.v_cmd = np.zeros(3, dtype=np.float64)
        self.v_base = np.zeros(2, dtype=np.float64)
        self._notes: List[str] = []

    # ---------------------------------------------------------------- LastPhase contract
    def start(self, ctx: BehaviorContext) -> None:
        c = self.cfg
        self._notes.append(
            f"t = {ctx.t_now_s:.2f} s: PNIntercept start "
            f"(N={c.n_pn:.1f}, Vc_des={c.v_close_des:.1f} m/s, "
            f"lock_w>={c.lock_w_thresh*100:.0f}%, |ax,ay|<={c.lock_center_deg:.1f} deg)"
        )

    def done(self, ctx: BehaviorContext) -> bool:
        return self._done

    def status(self) -> dict:
        f = lambda x, k=4: None if x is None or not math.isfinite(x) else round(float(x), k)  # noqa: E731
        return dict(
            mode=self.mode,
            locked=(self.mode == "locked_coast"),
            w_meas=f(self.w),
            h_meas=f(self.h),
            rho_m=f(self.rho, 2),
            r_slant_m=f(self.r_slant, 2),
            K=self.K,
            v_c_mps=f(self.v_c, 2),
            t_go_s=f(self.t_go, 2),
            los_rate_dps=f(self.los_rate_dps, 2),
            a_pn_mps2=f(self.a_pn_mag, 2),
            v_target_enu=[round(float(x), 2) for x in self.v_base],
            v_cmd_enu=[round(float(x), 2) for x in self.v_cmd],
        )

    def pop_notes(self) -> List[str]:
        n, self._notes = self._notes, []
        return n

    # ---------------------------------------------------------------- main planning step
    def plan(self, ctx: BehaviorContext) -> Optional[PlanTable]:
        st = ctx.states.latest() if ctx.states is not None else None
        if st is None:
            return None

        c, prm = self.cfg, ctx.prm
        # Ignore detections once locked_coast is active to avoid close-range bbox jitter
        if self.mode != "locked_coast":
            for d in ctx.detections:
                self._measure(ctx, d)

        tgt = ctx.target_now
        v_tgt_3d = (np.asarray(tgt.v_enu[:3], float) if tgt is not None else np.asarray(st.v_enu[:3], float)).copy()
        self.v_base = v_tgt_3d[:2].copy()

        # Row-0 initial state with smooth continuation from previous follow_plan
        p0 = np.asarray(st.p_enu, float) + np.asarray(st.v_enu, float) * max(ctx.t_now_s - st.t_s, 0.0)
        v0 = np.asarray(st.v_enu, float)
        yaw0 = float(st.yaw_rad)

        pl = ctx.follow_plan
        if pl is not None and pl.planner == "pn_intercept" and pl.t_s[0] <= ctx.t_now_s <= pl.t_s[-1]:
            pr, vr, yr = pl.at(ctx.t_now_s)
            if (np.linalg.norm(pr - p0) < 4.0 and
                    np.linalg.norm(vr - v0) < 3.0 and
                    abs(float(wrap_pi(yr - yaw0))) < 0.35):
                p0, v0, yaw0 = pr, vr, float(yr)

        n = int(round(c.horizon_s / c.dt_s)) + 1
        ts = ctx.t_now_s + c.dt_s * np.arange(n)

        dt_lost = (ctx.t_now_s - self.t_bbox) if self.t_bbox is not None else math.inf
        fresh = (self.t_bbox is not None and dt_lost <= c.lost_after_s and self.kf.initialized)
        is_terminal_close = (
            (math.isfinite(self.w) and self.w >= c.lock_w_thresh) or
            (math.isfinite(self.h) and self.h >= c.blind_h_thresh) or
            (math.isfinite(self.t_go) and self.t_go <= c.blind_tgo_s) or
            (math.isfinite(self.r_slant) and self.r_slant <= c.blind_range_m)
        )

        # ---- 1. Update finite state machine (FSM)
        if self.mode == "locked_coast":
            # Hold locked collision velocity vector until full punch-through past CPA
            elapsed = ctx.t_now_s - (self._coast_start_t or ctx.t_now_s)
            if elapsed >= self._coast_dur_s:
                if c.finish_after_coast:
                    self.mode = "done"
                    self._done = True
                    self._notes.append(
                        f"t = {ctx.t_now_s:.2f} s: PNIntercept LOCKED_COAST complete ({elapsed:.2f} s) -> DONE"
                    )
                else:
                    self.mode = "hold"
                    self._notes.append(
                        f"t = {ctx.t_now_s:.2f} s: PNIntercept LOCKED_COAST timeout ({elapsed:.2f} s) -> hold"
                    )

        elif fresh:
            if self.mode == "blind_coast":
                self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept re-acquired target -> pn_track")
            self.mode = "pn_track"
            self._coast_start_t = None

            # Trigger LOCKED_COAST at close range: scale-invariant via calibrated r_slant so wide-wingspan UAVs
            # (2.5–16 m span) stay in closed-loop PNG until genuinely close instead of locking at 20–30 m.
            center_lim = math.radians(c.lock_center_deg)
            close_force = math.isfinite(self.r_slant) and self.r_slant <= c.close_lock_range_m
            range_allows_w_lock = (
                (not math.isfinite(self.r_slant))
                or (self.r_slant <= 8.0)
                or (math.isfinite(self.w) and self.w >= 0.50)
            )
            cond_ok = close_force or (
                range_allows_w_lock and
                math.isfinite(self.w) and self.w >= c.lock_w_thresh and
                math.isfinite(self.ax) and math.isfinite(self.ay) and
                abs(self.ax) <= center_lim and abs(self.ay) <= center_lim
            )
            if cond_ok:
                if close_force:
                    self._enter_locked_coast(ctx, v0, yaw0, v_tgt_3d, prm)
                else:
                    if self._t_lock_cond is None:
                        self._t_lock_cond = ctx.t_now_s
                    if (ctx.t_now_s - self._t_lock_cond) >= c.lock_hold_s:
                        self._enter_locked_coast(ctx, v0, yaw0, v_tgt_3d, prm)
            else:
                self._t_lock_cond = None

        else:
            self._t_lock_cond = None
            if self.mode == "pn_track":
                if is_terminal_close:
                    self.mode = "blind_coast"
                    self._coast_start_t = ctx.t_now_s
                    vc_est = max(0.5 * (max(self.v_c, 0.0) + c.v_close_des), 5.0)
                    self._coast_dur_s = self._compute_coast_duration(self.r_slant, vc_est)
                    self._coast_v_ref = self._clamp_velocity(v0 + self.a_cmd_last * c.coast_lead_s, prm)
                    self._coast_yaw_hold = yaw0
                    self._notes.append(
                        f"t = {ctx.t_now_s:.2f} s: PNIntercept -> BLIND_COAST "
                        f"(w={self.w*100:.1f}%, r={self.r_slant:.1f} m, dur={self._coast_dur_s:.2f} s)"
                    )
                elif dt_lost <= c.far_lost_hold_s and self.kf.initialized:
                    # Brief far-range detection gap: keep pn_track using open-loop KF prediction
                    pass
                else:
                    self.mode = "hold"
                    self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept bbox lost far ({dt_lost:.2f} s) -> hold")
            elif self.mode == "blind_coast":
                elapsed = ctx.t_now_s - (self._coast_start_t or ctx.t_now_s)
                if elapsed >= self._coast_dur_s:
                    if c.finish_after_coast:
                        self.mode = "done"
                        self._done = True
                        self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept BLIND_COAST complete ({elapsed:.2f} s) -> DONE")
                    else:
                        self.mode = "hold"
                        self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept BLIND_COAST timeout -> hold")
            elif self.t_bbox is None:
                self.mode = "acquire"

        # ---- 2. Generate PlanTable rollout for active mode
        if self.mode == "pn_track":
            p, v, a, yaw = self._plan_pn_track(ctx, p0, v0, yaw0, v_tgt_3d, ts, n, prm)
        elif self.mode in ("locked_coast", "blind_coast"):
            p, v, a, yaw = self._plan_vel_hold(p0, v0, yaw0, self._coast_v_ref, self._coast_yaw_hold, ts, n, prm)
        else:
            # acquire / hold / done: hold safe base velocity and current yaw
            v_hold = np.array([v_tgt_3d[0], v_tgt_3d[1], 0.0], dtype=np.float64)
            p, v, a, yaw = self._plan_vel_hold(p0, v0, yaw0, v_hold, yaw0, ts, n, prm)

        self.v_cmd = v[min(2, n - 1)].copy()
        return PlanTable(
            t_s=ts, p_enu=p, v_enu=v, a_enu=a, yaw_rad=yaw,
            phase=np.full(n, PHASE_FOLLOW),
            t_ref_s=ctx.t_now_s,
            planner="pn_intercept",
            info=dict(status="ok", mode=self.mode),
        )

    # ---------------------------------------------------------------- enter center-lock coast
    def _enter_locked_coast(self, ctx: BehaviorContext, v0: np.ndarray,
                            yaw0: float, v_tgt_3d: np.ndarray, prm) -> None:
        c = self.cfg
        u_hat, _, h_hat, lnh_rate = self.kf.predict_at(ctx.t_now_s)
        self.u_last = u_hat
        r_est = (self.K / max(h_hat, 1e-4)) if self.K is not None else self.r_slant
        self.r_slant = r_est

        # Compute collision velocity vector along inertial LOS ray u_hat:
        # for a constant-velocity target, v_lock = v_tgt_3d + v_c_lock * u_hat closes directly along u_hat.
        v_c_lock = max(self.v_c, c.v_close_des)
        if ctx.target_now is not None:
            v_lock_raw = v_tgt_3d + v_c_lock * u_hat
        else:
            v_lock_raw = v0 + self.a_cmd_last * c.coast_lead_s

        self._coast_v_ref = self._clamp_velocity(v_lock_raw, prm)
        # Use conservative average closing speed (accounting for FC accel ramp) so coast never cuts off before CPA
        if ctx.target_now is not None:
            vc_now = float(np.dot(v0 - v_tgt_3d, u_hat))
            vc_target = float(np.dot(self._coast_v_ref - v_tgt_3d, u_hat))
            vc_actual = max(0.5 * (max(vc_now, 0.0) + max(vc_target, 0.0)), 5.0)
        else:
            vc_actual = max(0.5 * (max(self.v_c, 0.0) + v_c_lock), 5.0)
        self._coast_dur_s = self._compute_coast_duration(r_est, vc_actual)
        self._coast_yaw_hold = yaw0
        self._coast_start_t = ctx.t_now_s
        self.mode = "locked_coast"

        self._notes.append(
            f"t = {ctx.t_now_s:.2f} s: PNIntercept LOCKED "
            f"(w={self.w*100:.1f}%, ax={math.degrees(self.ax):.1f} deg, ay={math.degrees(self.ay):.1f} deg, "
            f"r={r_est:.1f} m, dur={self._coast_dur_s:.2f} s)"
        )

    def _compute_coast_duration(self, r_est: float, vc: float) -> float:
        c = self.cfg
        if math.isfinite(r_est) and r_est > 0.0 and vc > 1.0:
            dur = (r_est / vc) + c.lock_coast_margin_s
        else:
            dur = c.lock_coast_min_s
        return float(np.clip(dur, c.lock_coast_min_s, c.lock_coast_max_s))

    # ---------------------------------------------------------------- 3D PN guidance law
    def _plan_pn_track(self, ctx: BehaviorContext, p0: np.ndarray, v0: np.ndarray,
                       yaw0: float, v_tgt_3d: np.ndarray, ts: np.ndarray, n: int, prm):
        c = self.cfg
        u_hat, du_hat, h_hat, lnh_rate = self.kf.predict_at(ctx.t_now_s)
        self.u_last = u_hat

        # Update slant range and optical t_go estimates
        r_est = (self.K / max(h_hat, 1e-4)) if self.K is not None else 30.0
        nh = math.hypot(float(u_hat[0]), float(u_hat[1]))
        el = math.atan2(float(u_hat[2]), max(nh, 1e-6))
        self.r_slant = r_est
        self.rho = r_est * math.cos(el)
        self.t_go = (1.0 / lnh_rate) if lnh_rate > 0.05 else math.nan

        # Fuse closing velocity V_c from optical expansion rate and kinematics
        vc_vis = float(np.clip(r_est * lnh_rate, -10.0, c.v_c_max))
        if ctx.target_now is not None:
            vc_kin = float(np.dot(v0 - v_tgt_3d, u_hat))
            alpha = c.alpha_vc_vis if r_est > 10.0 else min(0.5, c.alpha_vc_vis + 0.2)
            vc = alpha * vc_vis + (1.0 - alpha) * vc_kin
        else:
            vc = vc_vis

        self.v_c = float(np.clip(vc, -10.0, c.v_c_max))
        vc_eff = float(np.clip(self.v_c, c.v_c_min_pn, c.v_c_max))

        # 3D Proportional Navigation (in 3D: (u x du) x u = du)
        los_omega = np.cross(u_hat, du_hat)
        self.los_rate_dps = math.degrees(float(np.linalg.norm(los_omega)))

        a_pn = c.n_pn * vc_eff * du_hat
        a_axial = c.k_close * (c.v_close_des - self.v_c) * u_hat
        # 3D collision-cone velocity alignment: drives perpendicular relative velocity v_rel_perp -> 0
        # so both lateral and vertical errors converge cleanly before close range, while PN cancels
        # target velocity uncertainty and maneuvers.
        if ctx.target_now is not None:
            v_rel = v0 - v_tgt_3d
            v_rel_perp = v_rel - float(np.dot(v_rel, u_hat)) * u_hat
            a_align = np.array([
                -c.k_xy_align * float(v_rel_perp[0]),
                -c.k_xy_align * float(v_rel_perp[1]),
                -c.k_z_align * float(v_rel_perp[2]),
            ], dtype=np.float64)
            an_align = float(np.linalg.norm(a_align))
            if an_align > c.a_align_max and an_align > 1e-9:
                a_align *= c.a_align_max / an_align
            a_pn = a_pn + a_align
        a_cmd_0 = self._clamp_accel(a_pn + a_axial, prm)

        self.a_pn_mag = float(np.linalg.norm(a_pn))
        self.a_cmd_last = a_cmd_0.copy()

        # Integrate PlanTable with exponentially decaying PN acceleration along horizon
        v = np.zeros((n, 3), dtype=np.float64)
        a = np.zeros((n, 3), dtype=np.float64)
        v[0] = v0
        for i in range(n - 1):
            tau = i * c.dt_s
            decay = math.exp(-tau / c.tau_a_decay)
            a_step = self._clamp_accel(a_pn * decay + a_axial * math.exp(-tau / (1.5 * c.tau_a_decay)), prm)
            v_next = self._clamp_velocity(v[i] + a_step * c.dt_s, prm)
            a[i] = (v_next - v[i]) / c.dt_s
            v[i + 1] = v_next
        a[-1] = a[-2] * 0.5
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.dt_s, axis=0)])

        # Point yaw directly at the inertial LOS azimuth (immune to high-pitch/roll yaw_rad coupling),
        # with integral bias yaw_i to cancel ~3 deg static FC yaw offset on Gazebo.
        yaw_goal = float(wrap_pi(math.atan2(float(u_hat[1]), float(u_hat[0])) - self.yaw_i))
        yaw = self._rollout_yaw(yaw0, yaw_goal, ts, prm)
        return p, v, a, yaw

    # ---------------------------------------------------------------- velocity hold (LOCKED_COAST / BLIND_COAST / HOLD)
    def _plan_vel_hold(self, p0: np.ndarray, v0: np.ndarray, yaw0: float,
                       v_ref: np.ndarray, yaw_goal: float, ts: np.ndarray, n: int, prm):
        c = self.cfg
        a_lim = min(c.a_max, float(prm.a_max_mps2))
        v = np.zeros((n, 3), dtype=np.float64)
        v[0] = v0
        alpha = 1.0 - math.exp(-c.dt_s / c.tau_v_hold)
        for i in range(1, n):
            dv = (v_ref - v[i - 1]) * alpha
            dn = float(np.linalg.norm(dv))
            if dn > a_lim * c.dt_s and dn > 1e-9:
                dv *= (a_lim * c.dt_s) / dn
            v[i] = self._clamp_velocity(v[i - 1] + dv, prm)
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.dt_s, axis=0)])
        a = np.vstack([np.diff(v, axis=0) / c.dt_s, np.zeros((1, 3))])
        yaw = self._rollout_yaw(yaw0, yaw_goal, ts, prm)
        return p, v, a, yaw

    # ---------------------------------------------------------------- detection measurement update
    def _measure(self, ctx: BehaviorContext, d: dict) -> None:
        if d.get("state") != "TRACK" or d.get("bbox") is None:
            return
        t = float(d["t"])
        st = ctx.states.at(t) or ctx.states.latest()
        if st is None:
            return

        x0, y0, x1, y1 = (float(b) for b in d["bbox"])
        W = float(d.get("width") or 1440)
        H = float(d.get("height") or 1080)
        w = (x1 - x0) / W
        h = (y1 - y0) / H
        if h <= 1e-4 or w <= 1e-4:
            return

        prm = ctx.prm
        ray = pixel_ray_enu(
            0.5 * (x0 + x1), 0.5 * (y0 + y1), W, H,
            prm.fov_h_deg, prm.fov_v_deg, prm.cam_tilt_deg,
            st.R_body, **mount_kw(prm),
        )
        if float(np.linalg.norm(ray)) < 1e-6:
            return

        # Robust median calibration of optical scale K = h * r_slant over initial frames
        tgt = ctx.target_now
        r_prior = float(np.linalg.norm(np.asarray(tgt.p_enu, float) - np.asarray(st.p_enu, float))) if tgt is not None else 30.0
        if len(self._k_samples) < self.cfg.k_calib_samples and r_prior > 5.0:
            self._k_samples.append(h * r_prior)
            self.K = float(np.median(self._k_samples))
            if len(self._k_samples) == 1 or len(self._k_samples) == self.cfg.k_calib_samples:
                self._notes.append(
                    f"t = {t:.2f} s: PNIntercept K = {self.K:.3f} m "
                    f"(n={len(self._k_samples)}, r_prior={r_prior:.1f} m)"
                )

        # Compensate camera lever-arm (cam_link offset in body FLU) and vertical aim-point bias
        # so the LOS ray is referenced to drone CG (base_link) -> target core.
        # This removes both static vertical parallax and spurious upward LOS rate as r -> 0.
        r_curr = (self.K / max(h, 1e-4)) if self.K is not None else r_prior
        r_eff = max(r_curr, self.cfg.lever_arm_min_range_m)
        r_cam_enu = st.R_body @ np.asarray(self.cfg.cam_offset_body_m, dtype=np.float64)
        aim_bias = np.array([0.0, 0.0, self.cfg.aim_z_bias_m], dtype=np.float64)
        ray_cg = ray * r_eff + r_cam_enu + aim_bias
        ray_cg_norm = float(np.linalg.norm(ray_cg))
        if ray_cg_norm < 1e-6:
            return
        ray_cg = ray_cg / ray_cg_norm

        accepted = self.kf.update(ray_cg, h, w, t)
        if not accepted:
            return

        self.h = h
        self.w = w
        ax, ay = bbox_center_angles((x0, y0, x1, y1), W, H, prm.fov_h_deg, prm.fov_v_deg)
        self.ax, self.ay = ax, ay
        if self.t_bbox is not None and self.cfg.k_yaw_i > 0.0 and self.mode == "pn_track":
            lim = math.radians(self.cfg.yaw_i_max_deg)
            dt_i = min(max(t - self.t_bbox, 0.0), 0.5)
            self.yaw_i = float(np.clip(self.yaw_i + self.cfg.k_yaw_i * ax * dt_i, -lim, lim))
        self.yaw_goal = float(st.yaw_rad) - ax - self.yaw_i
        self.t_bbox = t

    # ---------------------------------------------------------------- kinematic clamps
    def _clamp_accel(self, a: np.ndarray, prm) -> np.ndarray:
        c = self.cfg
        out = np.asarray(a, dtype=np.float64).copy()
        out[2] = float(np.clip(out[2], -c.az_max, c.az_max))
        a_lim = min(c.a_max, float(prm.a_max_mps2))
        an = float(np.linalg.norm(out))
        if an > a_lim and an > 1e-9:
            out *= a_lim / an
        return out

    def _clamp_velocity(self, v: np.ndarray, prm) -> np.ndarray:
        c = self.cfg
        out = np.asarray(v, dtype=np.float64).copy()
        out[2] = float(np.clip(out[2], -c.vz_max, c.vz_max))
        v_lim = min(c.v_max, float(prm.v_max_mps))
        vn = float(np.linalg.norm(out))
        if vn > v_lim and vn > 1e-9:
            out *= v_lim / vn
        return out

    def _rollout_yaw(self, yaw0: float, yaw_goal: float, ts: np.ndarray, prm) -> np.ndarray:
        lim = math.radians(float(prm.yaw_rate_max_dps))
        dyaw = float(wrap_pi(yaw_goal - yaw0))
        tau = ts - ts[0]
        yaw = wrap_pi(yaw0 + np.clip(dyaw * (1.0 - np.exp(-self.cfg.k_yaw * tau)), -lim * tau, lim * tau))
        return np.asarray(yaw, dtype=np.float64)


# =============================================================================
# 4. Factories
# =============================================================================

def make_pn_intercept() -> PNIntercept:
    """Default factory for DRONE_CHASE_FOLLOW_IMPL."""
    return PNIntercept(PNInterceptConfig())


def make_pn_intercept_fast() -> PNIntercept:
    """High-speed intercept factory."""
    return PNIntercept(PNInterceptConfig(
        n_pn=3.3,
        v_close_des=26.0,
        v_max=42.0,
        a_max=28.0,
        vz_max=15.0,
        az_max=22.0,
    ))

