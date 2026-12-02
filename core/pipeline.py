from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import List, Optional

import numpy as np

from .behavior import BehaviorRunner
from .camera_mount import mount_kw
from .ekf import Tracker, TrackerConfig, UpdateInfo
from .geo import GeoFrame
from .io_schema import Measurement, PredictionTable
from .mission import PHASE_GO, PHASE_HOVER, PHASE_TRACKING, ApproachLock, ArrivalDetector, FrozenTarget, brake_plan
from .planner_api import CarState, DroneState, Planner, PlannerParams, PlanTable
from .predictor import ENUPrediction, TrajectoryPredictor
from .visual import VisualCorrector
from .zoom import ZoomController, offset_norm, scale_offset_horizontal


@dataclass(frozen=True)
class PipelineConfig:
    predict_period_s: float = 0.1        # 10 Hz prediction table rate
    plan_period_s: float = 1.0 / 1.5     # 1.5 Hz receding-horizon planning rate
    closed_loop: bool = False
    replan_ref_tol_m: float = 3.0        # Replan from plan reference when measured state stays within this tolerance
    replan_ref_tol_mps: float = 2.0
    bias_sigma_pos_m: float = 0.5        # TrajectoryPredictor systematic position floor
    bias_sigma_vel_mps: float = 0.1
    v_max_target_mps: Optional[float] = None   # Predictor physical covariance speed cap (None disables)
    preview_plan: bool = True            # Generate preview trajectory during tracking before Go
    lock_approach: bool = True           # Lock initial open-loop approach plan until rendezvous
    lock_abort_m: float = 15.0           # Abort locked approach if position deviates beyond this threshold
    lock_abort_mps: float = 6.0
    zoom_settle_m: float = 2.0           # Only update zoom distance when drone is settled within this position error
    zoom_settle_mps: float = 1.0
    follow_a_max_mps2: float = 3.0       # Gentler horizontal accel limit during follow phase (<= 0 uses full limits)
    follow_j_max_mps3: float = 4.0       # Gentler horizontal jerk limit during follow phase (<= 0 uses full limits)
    visual_correction: bool = True       # Apply bbox visual bias correction to frozen target after Go


@dataclass
class PipelineCounters:
    n_meas: int = 0
    n_gated: int = 0
    n_ignored: int = 0       # Measurements received after Go while closed_loop is False
    n_dropped: int = 0       # Malformed or mismatched-clock measurements
    n_plans: int = 0
    n_plan_errors: int = 0


class ChasePipeline:
    def __init__(self, frame: GeoFrame, tracker_cfg: TrackerConfig, planner_params: PlannerParams,
                 planner: Optional[Planner] = None, cfg: Optional[PipelineConfig] = None, clock: Optional[str] = None) -> None:
        self.frame = frame
        self.cfg = cfg or PipelineConfig()
        self.prm = planner_params
        if planner is None:
            from .planner import SocpPlanner
            planner = SocpPlanner()
        self.planner = planner
        self.tracker = Tracker(tracker_cfg, clock=clock)
        self.predictor = TrajectoryPredictor(bias_sigma_pos_m=self.cfg.bias_sigma_pos_m,
                                             bias_sigma_vel_mps=self.cfg.bias_sigma_vel_mps,
                                             v_max_mps=self.cfg.v_max_target_mps)
        self.phase = PHASE_TRACKING
        self.frozen: Optional[FrozenTarget] = None
        self.t_go: Optional[float] = None
        self.pred: Optional[ENUPrediction] = None
        self.pred_version = 0
        self.plan: Optional[PlanTable] = None
        self.plan_version = 0
        self.plan_error = ""
        self.preview: Optional[PlanTable] = None      # Preview plan during tracking; not flown
        self.preview_version = 0
        self.last_info: Optional[UpdateInfo] = None
        self.count = PipelineCounters()
        self.notes: List[str] = []
        self.n_notes = 0                              # Cumulative note count for incremental logging
        self._next_pred = self._next_plan = -math.inf
        self.lock = ApproachLock(abort_m=self.cfg.lock_abort_m, abort_mps=self.cfg.lock_abort_mps)
        self.zoom = ZoomController()                  # Active after set_zoom() during follow phase
        # Arrival marks transition from approach (full dynamics, locked plan) to follow phase
        self.arrival = ArrivalDetector(planner_params.capture_pos_tol_m, planner_params.capture_vel_tol_mps)
        self.visual = VisualCorrector()               # Open-loop bbox target position bias corrector
        self._img_h = 0.0                             # Image height of the latest detection
        self.behavior = BehaviorRunner()              # Post-arrival behavior controller
        self._past_table_noted = False

    def ingest(self, m: Measurement) -> Optional[UpdateInfo]:
        if self.phase != PHASE_TRACKING and not self.cfg.closed_loop:
            self.count.n_ignored += 1
            return None
        try:
            info = self.tracker.update(m.to_enu(self.frame))
        except ValueError as e:
            self.count.n_dropped += 1
            self._note(f"dropped measurement t={m.t_meas_s:.3f}: {e}")
            return None
        self.count.n_meas += 1
        self.count.n_gated += info.status == "gated"
        self.last_info = info
        return info

    def estimate(self, t_now: float) -> Optional[CarState]:
        """Return target state at t_now from the EKF (tracking/closed-loop) or frozen table + visual bias."""
        if self._open_loop_go:
            c = self._frozen_raw(t_now)
            return replace(c, p_enu=c.p_enu + self.visual.bias_at(t_now), v_enu=c.v_enu + self.visual.rate_at(t_now))
        tr = self.tracker
        if not tr.initialized:
            return None
        ekf = tr.ekf
        t = max(t_now, ekf.t)
        x, P = ekf.state_at(t)
        z, _ = ekf.pos_vel(x, P)
        up = vup = 0.0
        if tr.alt.initialized:
            xa, _ = tr.alt.state_at(max(t, tr.alt.t))
            up, vup = float(xa[0]), float(xa[1])
        hd = ekf.model.heading(x)
        return CarState(t_s=t, p_enu=np.array([z[0], z[1], up]), v_enu=np.array([z[2], z[3], vup]),
                        psi_rad=math.nan if hd is None else float(hd))

    @property
    def _open_loop_go(self) -> bool:
        return self.phase != PHASE_TRACKING and not self.cfg.closed_loop and self.frozen is not None

    def _frozen_raw(self, t: float) -> CarState:
        """Return frozen target state at time t without visual bias."""
        return self.frozen.state_at(t)

    def table(self) -> Optional[PredictionTable]:
        return None if self.pred is None else self.predictor.to_table(self.pred, self.frame)

    def _predict(self, t_now: float, force: bool = False) -> bool:
        live = self.phase == PHASE_TRACKING or self.cfg.closed_loop
        if not live or not self.tracker.initialized:
            return False
        if not force and t_now < self._next_pred:
            return False
        self.pred = self.predictor.predict_enu(self.tracker, t_now)
        self.pred_version += 1
        self._next_pred = t_now + self.cfg.predict_period_s
        return True

    @property
    def can_go(self) -> bool:
        return self.phase == PHASE_TRACKING and self.tracker.initialized

    def go(self, t_now: float, drone: DroneState) -> str:
        if self.phase != PHASE_TRACKING:
            raise ValueError("already in Go state")
        if not self.tracker.initialized:
            raise ValueError("EKF not initialized: no prediction available to follow")
        self._predict(t_now, force=True)
        self.frozen = FrozenTarget(self.pred, self.estimate(t_now), t_now)
        self.phase, self.t_go = PHASE_GO, t_now
        self.preview = None
        self._next_plan = -math.inf
        self.step(t_now, drone)
        msg = f"Go t={t_now:.2f}: " + ("closed loop (EKF keeps tracking)" if self.cfg.closed_loop
                                        else "open loop on the frozen 60 s prediction")
        self._note(msg)
        return msg

    def _plan_params(self, t_now: float) -> PlannerParams:
        """Use full dynamics during approach and gentler horizontal accel/jerk after arrival."""
        c = self.cfg
        if not self.arrived or c.follow_a_max_mps2 <= 0:
            return self.prm
        return replace(self.prm, a_max_mps2=min(self.prm.a_max_mps2, c.follow_a_max_mps2),
                       j_max_mps3=min(self.prm.j_max_mps3, c.follow_j_max_mps3) if c.follow_j_max_mps3 > 0 else self.prm.j_max_mps3)

    def _start_state(self, drone: DroneState) -> DroneState:
        """Use the active plan reference for smooth replanning if tracking well; otherwise measured drone state."""
        if self.plan is None or self.phase == PHASE_TRACKING:
            return drone
        t = drone.t_s
        if not (self.plan.t_s[0] <= t <= self.plan.t_s[-1]):
            return drone
        p, v, yaw = self.plan.at(t)
        if np.linalg.norm(p - drone.p_enu) <= self.cfg.replan_ref_tol_m and \
                np.linalg.norm(v - drone.v_enu) <= self.cfg.replan_ref_tol_mps:
            return DroneState(t_s=t, p_enu=p, v_enu=v, yaw_rad=yaw, a_enu=self.plan.acc_at(t))
        return drone

    def step(self, t_now: float, drone: DroneState) -> bool:
        """Advance prediction and planning cycles at >= 10 Hz. Returns True when a new plan is produced."""
        self._predict(t_now)
        if self.phase == PHASE_TRACKING:
            self._preview(t_now, drone)
            return False
        if self.phase == PHASE_HOVER:
            return False
        if self.cfg.closed_loop:
            if self.pred is None:
                return False
            target = (self.pred, self.estimate(t_now))
        else:
            target = self.frozen.at(t_now)
            if target is not None and self.visual.t_bias is not None:   # Apply visual bias and drift to frozen table
                pr, c0 = target
                B = np.array([self.visual.bias_at(float(t)) for t in pr.t_s])
                V = np.array([self.visual.rate_at(float(t)) for t in pr.t_s])
                target = (replace(pr, p_enu=pr.p_enu + B, v_enu=pr.v_enu + V),
                          replace(c0, p_enu=c0.p_enu + self.visual.bias_at(t_now), v_enu=c0.v_enu + self.visual.rate_at(t_now)))
            if target is None:                         # Only reached when FrozenTarget.extend is False
                self.phase = PHASE_HOVER
                self.plan = brake_plan(drone, self.prm)
                self.plan_version += 1
                self._note(f"t={t_now:.2f}: prediction exhausted -> brake + hover")
                return True
            if not self._past_table_noted and self.frozen.past_table(t_now):
                self._past_table_noted = True
                self._note(f"t={t_now:.2f}: frozen 60 s prediction used up -> keep following by camera "
                           f"(constant-velocity extrapolation + bbox correction, {self.visual.n_updates} bbox updates so far)")
        self._check_arrival(t_now, drone)
        if not self.behavior.visual_follow_running:       # VisualFollow reads zoom_frac directly
            self._zoom_step(t_now, drone)
        if t_now < self._next_plan:
            return False
        bp = self.behavior.plan_period_s                 # Active behavior may request a faster period
        self._next_plan = t_now + (self.cfg.plan_period_s if bp is None else bp)
        # Lock only during open-loop approach; follow phase replans receding horizon for visual/zoom updates
        locking = self.cfg.lock_approach and not self.cfg.closed_loop and not self.arrived
        if locking:
            n_ab = self.lock.n_aborts
            if self.lock.hold(self.plan, drone):
                return False                         # Keep locked approach plan
            if self.lock.n_aborts != n_ab:
                self._note(self.lock.last_abort)
        follow = lambda: self.planner.plan(self._start_state(drone), target[0], target[1], self._plan_params(t_now))  # noqa: E731
        try:
            if self.behavior.active is not None:
                # LAST_PHASE uses full drone limits rather than reduced follow-phase limits
                prm_b = self.prm if self.behavior.last_phase_running else self._plan_params(t_now)
                ctx = self.behavior.context(t_now, self._start_state(drone), target[0], target[1], prm_b, self.plan,
                                            zoom_frac=self.zoom.target)
                if self.behavior.check_done(ctx):
                    for n_ in self.behavior.pop_notes():
                        self._note(n_)
                    self.phase = PHASE_HOVER
                    self.plan = brake_plan(drone, self.prm)
                    self.plan_version += 1
                    self._note(f"t={t_now:.2f}: LAST_PHASE done -> brake + hover")
                    return True
                self.plan = self.behavior.plan(ctx, follow)
                for n_ in self.behavior.pop_notes():
                    self._note(n_)
            else:
                self.plan = follow()
            self.plan_error = ""
            self.count.n_plans += 1
        except Exception as e:                       # Keep prior plan if planner raises
            self.plan_error = f"{type(e).__name__}: {e}"
            self.count.n_plan_errors += 1
            return False
        self.plan_version += 1
        if locking and self.lock.offer(self.plan, t_now):
            self._note(f"t={t_now:.2f}: approach locked until rendezvous t={self.lock.t_until_s:.2f} "
                       f"(T_c {self.lock.t_until_s - t_now:.1f} s)")
        return True

    @property
    def arrived(self) -> bool:
        return self.arrival.arrived

    @property
    def t_arrive_s(self) -> Optional[float]:
        """Seconds elapsed from Go to arrival, or None if still approaching."""
        return None if self.arrival.t_s is None or self.t_go is None else self.arrival.t_s - self.t_go

    def arrival_errors(self, t_now: float, drone: DroneState):
        """Return (|p - p_follow|, |v - v*|) from measured drone state, where v* = achievable_velocity(v_target)."""
        f = self.follow_point(t_now)
        if f is None:
            return math.nan, math.nan
        from .planner import achievable_velocity
        v_star = achievable_velocity(np.asarray(f[1], float), self.prm)
        return float(np.linalg.norm(drone.p_enu - f[0])), float(np.linalg.norm(drone.v_enu - v_star))

    def _check_arrival(self, t_now: float, drone: DroneState) -> None:
        if self.phase != PHASE_GO or self.arrived:
            return
        d, dv = self.arrival_errors(t_now, drone)
        if not self.arrival.update(t_now, d, dv):
            return
        self.lock.reset()                               # Transition immediately to receding-horizon follow phase
        self._next_plan = -math.inf
        self._note(f"t={t_now:.2f}: ARRIVED at the follow point {self.t_arrive_s:.2f} s after Go ({self.arrival.mode}: "
                   f"{d:.1f} m, {dv:.1f} m/s from it) -> approach done, follow phase")

    def begin_behavior(self, name: str, t_now: float) -> str:
        """Start post-approach behavior (`"follow"` or `"last_phase"`) at t_now."""
        self.behavior.select(name)
        msg = self.behavior.begin(t_now)
        self._next_plan = -math.inf
        self._note(msg)
        return msg

    def add_drone_state(self, t_s: float, p_enu, v_enu, q_xyzw) -> None:
        """Record measured drone state (body FLU -> ENU quaternion) for pose interpolation at image stamps."""
        self.behavior.add_state(t_s, p_enu, v_enu, q_xyzw)

    @property
    def fast_replan(self) -> bool:
        """True when the active behavior requests immediate replanning on detections."""
        return self.phase == PHASE_GO and self.behavior.plan_period_s is not None

    def set_zoom(self, frac: Optional[float]) -> None:
        """Set desired bbox height fraction in [0, 1], or None to disable zoom control."""
        self.zoom.set_target(frac)
        self._note(f"zoom target {'off' if self.zoom.target is None else f'{100 * self.zoom.target:.1f} %'}")

    def add_detection(self, d: dict, cam_pose: Optional[tuple] = None) -> None:
        """Process a detector message. Forwards all detections to active image-driven behaviors and
        updates visual bias / zoom controller for TRACK bboxes."""
        if self.behavior.add_detection(d):
            self._next_plan = -math.inf
        if d.get("state") != "TRACK" or d.get("bbox") is None:
            return
        t, bb, W, H = float(d["t"]), d["bbox"], float(d.get("width") or 0), float(d.get("height") or 0)
        self._img_h = H
        if self.cfg.visual_correction and self._open_loop_go and cam_pose is not None and W > 0 and H > 0:
            o = self.prm
            if not self.visual.update(bb, W, H, cam_pose[0], cam_pose[1], self._frozen_raw(t).p_enu, o.fov_h_deg,
                                      o.fov_v_deg, o.cam_tilt_deg, t, mount_kw(o)):
                return                                 # Skip rejected bbox for zoom as well
        self.zoom.add_bbox(t, bb, H, W)

    @property
    def follow_dist_m(self) -> float:
        return offset_norm(self.prm.offset_dx_m, self.prm.offset_dy_m, self.prm.offset_h_m)

    def follow_point(self, t_now: float) -> Optional[tuple]:
        """Return (follow_point_enu, target_vel_enu, target_pos_enu) at t_now using the current FLU offset."""
        car = self.estimate(t_now)
        if car is None:
            return None
        psi = car.psi_rad
        if not math.isfinite(psi):
            psi = math.atan2(car.v_enu[1], car.v_enu[0])
        c, s_ = math.cos(psi), math.sin(psi)
        o = self.prm
        fp = car.p_enu + np.array([c * o.offset_dx_m - s_ * o.offset_dy_m, s_ * o.offset_dx_m + c * o.offset_dy_m, o.offset_h_m])
        return fp, car.v_enu, car.p_enu

    def settled(self, t_now: float, drone: DroneState) -> bool:
        """True when in follow phase and drone position/velocity are within zoom settle tolerances."""
        if self.phase != PHASE_GO or not self.arrived:
            return False
        f = self.follow_point(t_now)
        pl = self.plan
        if f is None or pl is None or not (pl.t_s[0] <= t_now <= pl.t_s[-1]):
            return False
        # Compare velocity against the active plan reference (which tracks visually corrected target velocity)
        _, v_ref, _ = pl.at(t_now)
        return bool(np.linalg.norm(f[0] - drone.p_enu) <= self.cfg.zoom_settle_m and
                    np.linalg.norm(v_ref - drone.v_enu) <= self.cfg.zoom_settle_mps)

    def _zoom_step(self, t_now: float, drone: DroneState) -> None:
        settled = self.settled(t_now, drone)
        d_old = self.follow_dist_m
        f = self.follow_point(t_now) if self.zoom.target is not None else None
        d_act = None if f is None else float(np.linalg.norm(drone.p_enu - f[2]))
        d_lo = max(self.prm.safe_dist_m, math.hypot(0.5, self.prm.offset_h_m))   # Preserve altitude: d >= |h|
        use_model = self.cfg.visual_correction and self._open_loop_go
        d_new = self.zoom.update(t_now, d_old, settled, d_lo, d_act, self.visual.K_px_m if use_model else None, self._img_h)
        if d_new is None:
            return
        dx, dy, h = scale_offset_horizontal(self.prm.offset_dx_m, self.prm.offset_dy_m, self.prm.offset_h_m, d_new)
        self.prm = replace(self.prm, offset_dx_m=dx, offset_dy_m=dy, offset_h_m=h)
        self.lock.reset()                            # Trigger immediate replan for updated follow offset
        self._next_plan = -math.inf
        self._note(f"t={t_now:.2f}: zoom bbox {100 * self.zoom.h_meas:.1f} % -> {100 * self.zoom.target:.1f} %: "
                   f"follow distance {d_old:.1f} -> {d_new:.1f} m ({self.zoom.state})")

    def _preview(self, t_now: float, drone: DroneState) -> None:
        """Periodically compute a non-executed preview plan from the stationary drone during tracking."""
        if not self.cfg.preview_plan or self.pred is None or t_now < self._next_plan:
            return
        self._next_plan = t_now + self.cfg.plan_period_s
        try:
            self.preview = self.planner.plan(drone, self.pred, self.estimate(t_now), self.prm)
            self.plan_error = ""
        except Exception as e:
            self.plan_error = f"preview: {type(e).__name__}: {e}"
            return
        self.preview_version += 1

    def status(self) -> dict:
        shown = self.plan if self.plan is not None else self.preview
        info = dict(shown.info) if shown is not None else {}
        return dict(phase=self.phase, closed_loop=self.cfg.closed_loop, tracking=self.tracker.initialized,
                    model=self.tracker.active_model, t_go=self.t_go, pred_version=self.pred_version,
                    plan_version=self.plan_version, preview_version=self.preview_version, plan_status=info.get("status"), T_c_s=info.get("T_c_s"),
                    solve_ms=info.get("solve_ms"), plan_error=self.plan_error, approach_locked=self.lock.active,
                    lock_until=self.lock.t_until_s, n_locks=self.lock.n_locks, n_lock_aborts=self.lock.n_aborts,
                    follow_dist_m=self.follow_dist_m, arrived=self.arrived, t_arrive_s=self.t_arrive_s,
                    arrive_mode=self.arrival.mode, arrive_d_m=self.arrival.d_m, arrive_dv_mps=self.arrival.dv_mps,
                    behavior=self.behavior.active, **self.behavior.status(),
                    **self.zoom.status(), **self.visual.status(),
                    **vars(self.count))

    def _note(self, s: str) -> None:
        self.notes.append(s)
        self.n_notes += 1
        del self.notes[:-50]
