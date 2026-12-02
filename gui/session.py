from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from core.ekf import Tracker, TrackerConfig, UpdateInfo
from core.geo import GeoFrame, Origin
from core.io_schema import Measurement, PredictionTable
from core.mission import (PHASE_GO, PHASE_HOVER, PHASE_TRACKING, ApproachLock, ArrivalDetector, FrozenTarget, brake_plan,
                          car_state_at)
from core.planner_api import CarState, DroneState, PlanTable, Planner
from core.planner_stub import StraightLineStubPlanner


def make_default_planner() -> Planner:
    """Create SocpPlanner when cvxpy/clarabel is available, falling back to StraightLineStubPlanner."""
    try:
        from core.planner import SocpPlanner
        return SocpPlanner()
    except ImportError:
        return StraightLineStubPlanner()

from core.predictor import ENUPrediction, TrajectoryPredictor, write_csv
from sim.dataset import load_dataset
from sim.link import run_link
from sim.link_config import LinkConfig
from sim.replay import arrival_time, load_measurements_csv, load_truth_csv
from sim.scenario import Scenario, extend_scenario, simulate

try:                                              # Optional planner helpers for FOV evaluation and follow-reference rendering
    from core.planner import achievable_velocity, body_axes, camera_margins, drag_accel, follow_reference
except ImportError:                               # pragma: no cover
    achievable_velocity = body_axes = camera_margins = drag_accel = follow_reference = None
from sim.vehicle import TruthTrajectory

from core.behavior import BEHAVIOR_LAST_PHASE, BehaviorRunner, R_to_quat_xyzw, check_behavior, make_last_phase
from sim.ideal_bbox import ideal_detection
from .params import GuiSettings, apply_auto_cam, apply_cam_focal, get_path, planner_preset, set_path
from .snapshot import ERR_HORIZONS_S, FrameSnapshot, MeasEvent
from .sources import BufferedSource, MeasurementSource, UdpJsonSource

TRUTH_DISPLAY_DT_S = 0.1          # Downsample 50 Hz truth to 10 Hz for plotting (metrics still use full-rate truth)
FF_PERIOD_S = 1.0                 # Re-predict and replan at 1 Hz while seeking
ORIGIN_WARN_M = 20_000.0
LP_FRAME_DT_S = 0.05              # LAST_PHASE step per camera frame (20 Hz) using ideal bboxes
LP_IDEAL_TARGET_SIZE_M = 0.6      # Assumed Iris-sized target diameter for ideal bbox generation


class Session:
    def __init__(self, root: Path, settings: Optional[GuiSettings] = None, frame: Optional[GeoFrame] = None,
                 planner: Optional[Planner] = None) -> None:
        self.root = Path(root)
        self.frame = frame or GeoFrame.from_json(self.root / "configs" / "origin.json")
        self.settings = apply_auto_cam(settings or GuiSettings.default(self.root))
        self.planner: Planner = planner or make_default_planner()
        self.link_cfg_path = self.root / "configs" / "link_long_range.yaml"     # Long-range ISAC config (detection up to 2000 m)
        self.source: Optional[MeasurementSource] = None
        self.truth: Optional[TruthTrajectory] = None
        self._truth_disp: Optional[np.ndarray] = None       # (n, 4) [t, E, N, U]
        self.messages: List[str] = []
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._ff = False
        self._go_at: Optional[float] = None               # Timestamp of Let's go (retained across seek for deterministic replay)
        self.base_enu, self.base_name = np.zeros(3), "BS (ENU origin)"             # Dashboard reference Base position and label
        self.display_horizon_s = 10.0                     # Horizon for rendering prediction and drone plan beyond t_ref
        self._reload = None                               # Callback to reload active source when Origin or target changes
        self._scenario: Optional[Tuple[Path, Optional[int]]] = None
        self._reset_runtime()

    # --- Initialization and reset ---
    def _make_filters(self) -> None:
        self.tracker = Tracker(self.settings.tracker, clock=None)
        self.predictor = TrajectoryPredictor(bias_sigma_pos_m=self.settings.bias_sigma_pos_m,
                                             bias_sigma_vel_mps=self.settings.bias_sigma_vel_mps,
                                             v_max_mps=self.settings.target.v_max_mps or None)

    def _reset_runtime(self) -> None:
        self._make_filters()
        span = self.source.time_span() if self.source else None
        t_first = span[0] if span else 0.0
        if self.truth is not None:
            t_first = min(t_first, self.truth.t0_s) if span else self.truth.t0_s
        self.t0 = float(t_first)
        if self.truth is not None:
            self.t1: Optional[float] = max(float(self.truth.t1_s), span[1] if span else -math.inf)
        else:
            self.t1 = float(span[1]) if span else None
        live = self.source is not None and self.source.open_ended
        if self.settings.sim_duration_s > 0 and not live:  # Apply user duration cap for finite sources
            self.t1 = self.t0 + self.settings.sim_duration_s
        self.t_now = self.t0
        self.finished = False
        self.arrived = False                              # Paused at the follow point breakpoint (settings.stop_at_arrival)
        self._arrival_released = False                    # Set by resume_after_arrival() so arrival pause triggers once per flight
        self.behavior = BehaviorRunner(self.settings.after_approach,  # Post-approach behavior runner (core/behavior.py)
                                       getattr(self, "last_phase_factory", make_last_phase))
        self._hover_at = math.nan                         # Timestamp of entering hover phase (for phase timeline)
        self.events: Deque[MeasEvent] = deque(maxlen=400)
        self._xy_meas: Deque[Tuple[float, float, float]] = deque(maxlen=400)       # (E, N, U) measurements (U = NaN if missing)
        self._xy_gated: Deque[Tuple[float, float, float]] = deque(maxlen=200)
        self._track: Deque[Tuple[float, float, float, float]] = deque(maxlen=20000)     # (t, E, N, U)
        self._drone_hist: Deque[Tuple[float, float, float]] = deque(maxlen=20000)
        self.n_meas = self.n_gated = self.n_oosm = self.n_partial = 0
        self.log_version = 0
        self.last_status = ""
        self.pred: Optional[ENUPrediction] = None
        self.table: Optional[PredictionTable] = None
        self.pred_version = 0
        self.plan: Optional[PlanTable] = None
        self.plan_version = 0
        self.plan_error = ""
        self._next_pred_t = self._next_plan_t = -math.inf
        self.phase = PHASE_TRACKING
        self.frozen: Optional[FrozenTarget] = None
        self._past_table_noted = False
        self.lock = ApproachLock()                         # Locked approach trajectory in open-loop mode (settings.lock_approach)
        self.n_ignored = 0                                 # Measurements received and ignored after Let's go
        self.meas_pos = np.full(3, np.nan)                 # Latest raw ISAC measurement in ENU for dashboard display
        self.meas_vel = np.full(3, np.nan)
        self.d_true_now = self.d_true_min = math.nan       # Drone-to-true-target distance (when ground truth is available)
        self.in_fov_now: Optional[bool] = None
        # Follow-point arrival metrics (predicted target vs. ground truth)
        self.t_arrive_pred = self.t_arrive_true = math.nan          # Elapsed seconds since Let's go (NaN until reached)
        self._arrival: Optional[ArrivalDetector] = None              # Shared arrival criterion with chase_node (created on Let's go)
        self.d_follow_pred = self.d_follow_true = math.nan          # Current distance to follow point [m]
        self._fov_time = self._go_time = 0.0
        self._err_pairs: Optional[np.ndarray] = None
        self._err_by_h: Dict[float, float] = {}
        self._err_up_by_h: Dict[float, float] = {}
        d = self.settings.drone
        self.drone = DroneState(t_s=self.t0, p_enu=np.array([d.e_m, d.n_m, d.u_m]), v_enu=np.zeros(3), yaw_rad=0.0)
        self._drone_hist.append((d.e_m, d.n_m, d.u_m))
        self.draw_serial = 0
        if self.source is not None:
            self.source.reset()

    def reset(self) -> None:
        """Rewind to t0, clear filters/plans/drone state, and cancel Let's go while keeping source and settings."""
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._go_at = None
        self._reset_runtime()

    # --- Source loading ---
    def _set_source(self, src: MeasurementSource, truth: Optional[TruthTrajectory]) -> None:
        if self.source is not None and self.source is not src:
            self.source.close()
        self.source, self.truth = src, truth
        self._go_at = None
        self._truth_disp = None
        self.base_enu, self.base_name = np.zeros(3), "BS (ENU origin)"             # Origin coincides with ISAC base station (CONVENTIONS section 6)
        if truth is not None:
            k = max(int(round(TRUTH_DISPLAY_DT_S / truth.dt_s)), 1)
            idx = np.unique(np.append(np.arange(0, len(truth), k), len(truth) - 1))
            self._truth_disp = np.column_stack([truth.t_s[idx], truth.pE_m[idx], truth.pN_m[idx], truth.pU_m[idx]])
        self._reset_runtime()

    def list_scenarios(self) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        for d in ("scenarios", "scenarios_long", "scenarios_air"):
            for p in sorted((self.root / "configs" / d).glob("*.yaml")):
                out[p.stem] = p
        return out

    @staticmethod
    def design_speed(scn: Scenario) -> float:
        """Return the scenario's maximum design speed, capped by its vehicle max_speed_mps."""
        sp = [float(g.speed_mps) for g in scn.segments if getattr(g, "speed_mps", None)]
        if scn.start_speed_mps is not None:
            sp.append(float(scn.start_speed_mps))
        cap = float((scn.vehicle or {}).get("max_speed_mps", math.inf))
        return min(max(sp), cap) if sp else min(cap, 45.0)

    @staticmethod
    def _extend(scn: Scenario, truth, need_s: float) -> Scenario:
        """Extend a scenario by need_s seconds via sim.scenario.extend_scenario."""
        return extend_scenario(scn, truth, need_s)

    def set_duration(self, duration_s: float) -> str:
        """Set simulation end time to t0 + duration_s (0 = source duration), regenerating simulated scenarios."""
        if duration_s < 0:
            raise ValueError("duration_s ≥ 0")
        self.settings = replace(self.settings, sim_duration_s=float(duration_s))
        if self._scenario is not None:
            path, seed = self._scenario
            return self.load_scenario(path, seed, keep_speed=True)
        go = self._go_at
        self._reset_runtime()
        self._go_at = go
        return "end time " + ("from the source" if duration_s == 0 else f"= t0 + {duration_s:.0f} s")

    def load_scenario(self, path: Path, seed: Optional[int] = None, keep_speed: bool = False) -> str:
        """Load and simulate a scenario YAML, applying settings.target and extending to sim_duration_s if needed."""
        raw = Scenario.from_file(path)
        if not keep_speed and self.settings.target.speed_from_scenario:
            self.settings = apply_auto_cam(replace(self.settings, target=replace(self.settings.target, v_max_mps=self.design_speed(raw))))
            self._make_filters()
        scn = self._apply_target(raw)
        if seed:                                 # Pass GUI seed into Scenario (matches ros2_nodes/scenario_node for identical Gazebo truth)
            scn = replace(scn, seed=int(seed))
        truth = simulate(scn)
        dur = self.settings.sim_duration_s
        if dur > 0 and truth.t1_s - truth.t0_s < dur:
            scn = self._extend(scn, truth, dur - (truth.t1_s - truth.t0_s))
            truth = simulate(scn)
        res = run_link(truth, LinkConfig.from_file(self.link_cfg_path), self.frame, scn.seed if seed is None else seed)
        src = BufferedSource(res.measurements, name=f"sim:{scn.name} (seed {res.seed})", clock=truth.clock)
        self._set_source(src, truth)
        st = LinkConfig.from_file(self.link_cfg_path).station
        self.base_enu, self.base_name = np.array([st.e_m, st.n_m, st.up_m], float), "base station (BS)"
        self._scenario = (Path(path), seed)
        self._reload = lambda: self.load_scenario(path, seed, keep_speed=True)
        st = res.stats()
        return f"{scn.name}: {st['n_delivered']}/{st['n_epochs']} messages delivered, {st['n_out_of_sequence']} out-of-sequence"

    def load_dataset(self, meta_path: Path) -> str:
        meta_path = Path(meta_path)
        import json
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        msg = ""
        o = meta.get("origin")
        if o:
            new = Origin(float(o["lat_deg"]), float(o["lon_deg"]), float(o.get("alt_m", 0.0)),
                         str(o.get("alt_datum", meta.get("alt_datum", "AMSL"))))
            cur = self.frame.origin
            if (new.lat_deg, new.lon_deg, new.alt_m) != (cur.lat_deg, cur.lon_deg, cur.alt_m):
                self.frame = GeoFrame(new)
                msg = "Origin changed to match the dataset (truth ENU is only valid for its own Origin). "
        ds = load_dataset(meta_path, frame=self.frame)
        self._set_source(BufferedSource(list(ds.stream), name=f"dataset:{ds.name}", clock=ds.truth.clock), ds.truth)
        self._scenario, self._reload = None, None          # Datasets are bound to their own Origin and cannot be reloaded under a new one
        return msg + f"dataset {ds.name}: {len(ds.stream)} messages"

    def load_meas_csv(self, path: Path, truth_csv: Optional[Path] = None) -> str:
        ms = list(load_measurements_csv(path, self.frame))
        truth = load_truth_csv(truth_csv) if truth_csv else None
        self._set_source(BufferedSource(ms, name=f"csv:{Path(path).stem}", clock=ms[0].clock if ms else "SIM"), truth)
        self._scenario = None
        self._reload = lambda: self.load_meas_csv(path, truth_csv)
        return f"{Path(path).name}: {len(ms)} messages" + (" + truth" if truth else " (no truth)")

    def load_truth_csv_only(self, path: Path) -> str:
        """Attach a ground-truth CSV to the current source for evaluation."""
        truth = load_truth_csv(path)
        src = self.source or BufferedSource(name="(no data yet)")
        self._set_source(src, truth)
        return f"truth {Path(path).name}: {len(truth)} samples"

    def use_manual(self, clock: str = "SIM") -> None:
        self._set_source(BufferedSource(name="Manual", clock=clock, open_ended=True), None)
        self._scenario, self._reload = None, None

    def use_udp(self, host: str, port: int, clock: str = "SIM") -> str:
        src = UdpJsonSource(host, port, clock=clock)
        self._set_source(src, None)
        self._scenario, self._reload = None, None
        return f"listening on UDP {host}:{src.port}"

    @property
    def is_manual(self) -> bool:
        return isinstance(self.source, BufferedSource) and self.source.name == "Manual"

    def check_origin(self, n: int = 20) -> float:
        """Return max horizontal distance [m] from Origin across the first n measurements."""
        if not isinstance(self.source, BufferedSource) or not len(self.source):
            return 0.0
        d = 0.0
        for m in self.source._m[:n]:
            if m.has_pos_h:
                e, nn, _ = self.frame.geodetic_to_enu(m.lat_deg, m.lon_deg, self.frame.origin.alt_m)
                d = max(d, float(math.hypot(e, nn)))
        return d

    def recenter_origin_on_first_measurement(self) -> None:
        """Move Origin to the first measurement (only valid when no ENU ground truth is attached)."""
        for m in self.source._m:
            if m.has_pos_h:
                a = m.alt_amsl_m if m.has_alt else self.frame.origin.alt_m
                self.frame = GeoFrame(Origin(m.lat_deg, m.lon_deg, a, self.frame.origin.alt_datum))
                self._reset_runtime()
                return

    def push_manual(self, m: Measurement) -> None:
        assert isinstance(self.source, BufferedSource)
        self.source.push(m)
        self.advance(0.0)

    # --- Origin, target, and drone configuration ---
    def _apply_target(self, scn: Scenario) -> Scenario:
        """Override simulated scenario start pose and max speed from settings.target."""
        tg = self.settings.target
        veh = dict(scn.vehicle or {})
        veh["max_speed_mps"] = float(tg.v_max_mps)
        kw = dict(vehicle=veh)
        if tg.override_start:
            e, n, u = self.target_start_enu()
            kw.update(start_e_m=e, start_n_m=n, start_up_m=u, start_psi_rad=math.radians(tg.psi_deg))
        return replace(scn, **kw)

    def target_start_enu(self) -> Tuple[float, float, float]:
        """Return target start position in ENU [m] from settings.target (NaN falls back to Origin)."""
        tg = self.settings.target
        if tg.start_frame == "enu":
            return tuple(0.0 if math.isnan(c) else float(c) for c in (tg.e_m, tg.n_m, tg.u_m))
        o = self.frame.origin
        lat = o.lat_deg if math.isnan(tg.lat_deg) else tg.lat_deg
        lon = o.lon_deg if math.isnan(tg.lon_deg) else tg.lon_deg
        alt = o.alt_m if math.isnan(tg.alt_amsl_m) else tg.alt_amsl_m
        return tuple(float(c) for c in self.frame.geodetic_to_enu(lat, lon, alt))

    def set_target(self, **kw) -> str:
        """Update settings.target fields and regenerate the active scenario if one is loaded."""
        if "v_max_mps" in kw and not kw["v_max_mps"] > 0.0:
            raise ValueError("v_max_mps must be > 0")
        self.settings = apply_auto_cam(replace(self.settings, target=replace(self.settings.target, **kw)))
        self._dirty_plan = True
        if self._scenario is not None:
            path, seed = self._scenario
            return self.load_scenario(path, seed, keep_speed=True)
        self._dirty_predict = True                        # Non-sim source: only predictor speed cap changes
        return "target max speed applied to the predictor (start position only affects simulated scenarios)"

    def drone_start_geodetic(self) -> Tuple[float, float, float]:
        d = self.settings.drone
        lat, lon, alt = self.frame.enu_to_geodetic([d.e_m, d.n_m, d.u_m])
        return float(lat), float(lon), float(alt)

    def set_drone_start_geodetic(self, lat_deg: float, lon_deg: float, alt_amsl_m: float) -> None:
        e, n, u = (float(c) for c in self.frame.geodetic_to_enu(lat_deg, lon_deg, alt_amsl_m))
        self.settings = replace(self.settings, drone=replace(self.settings.drone, e_m=e, n_m=n, u_m=u))
        self._place_drone_if_idle()

    def _place_drone_if_idle(self) -> None:
        """Reposition the waiting drone immediately when its start position changes before Let's go."""
        if self.phase != PHASE_TRACKING:
            return
        d = self.settings.drone
        self.drone = DroneState(self.t_now, np.array([d.e_m, d.n_m, d.u_m]), np.zeros(3), self.drone.yaw_rad)
        self._drone_hist.clear()
        self._drone_hist.append((d.e_m, d.n_m, d.u_m))
        self._next_plan_t = -math.inf

    def set_origin(self, lat_deg: float, lon_deg: float, alt_amsl_m: float) -> str:
        """Update the shared Origin, preserving drone GPS coordinates and reloading sim/CSV sources."""
        new = Origin(float(lat_deg), float(lon_deg), float(alt_amsl_m), self.frame.origin.alt_datum)
        lat, lon, alt = self.drone_start_geodetic()
        self.frame = GeoFrame(new)
        e, n, u = (float(c) for c in self.frame.geodetic_to_enu(lat, lon, alt))
        self.settings = replace(self.settings, drone=replace(self.settings.drone, e_m=e, n_m=n, u_m=u))
        if self._reload is not None:
            return "Origin changed; source reloaded. " + self._reload()
        self._go_at = None
        self._reset_runtime()
        return "Origin changed" + (" (dataset keeps its own Origin: reload it to compare with truth)" if self.truth else "")

    def save_origin(self, path: Optional[Path] = None) -> Path:
        """Write the current Origin to configs/origin.json (or path)."""
        import json
        path = Path(path) if path else self.root / "configs" / "origin.json"
        o = self.frame.origin
        path.write_text(json.dumps({"lat_deg": o.lat_deg, "lon_deg": o.lon_deg, "alt_m": o.alt_m,
                                    "alt_datum": o.alt_datum}) + "\n", encoding="utf-8")
        return path

    def apply_planner_preset(self, name: str) -> None:
        """Apply a drone dynamics preset ('iris', 'ksisr', 'fpv', or 'standard'), preserving offsets, camera, and delays."""
        from .gazebo_launch import VEHICLES, vehicle_dynamics
        if name in VEHICLES:
            p = replace(self.settings.planner, **vehicle_dynamics(name))
        else:
            p = planner_preset(name, self.settings.planner, self.settings.target.v_max_mps)
        self.settings = apply_auto_cam(replace(self.settings, planner=p))
        self._dirty_plan = True

    # --- Let's go ---
    def lets_go(self) -> str:
        """Launch the mission: freeze prediction/EKF (open-loop) and start tracking the plan."""
        if self.phase != PHASE_TRACKING:
            raise ValueError("already launched (press Reset to track again)")
        if not self.tracker.initialized:
            raise ValueError("EKF is not initialised yet: no prediction to follow")
        self._maybe_predict(force=True)
        car0 = self.estimate()
        self.frozen = FrozenTarget(self.pred, car0, self.t_now)
        self._past_table_noted = False
        self.phase = PHASE_GO
        self._go_at = self.t_now
        self.d_true_min = math.nan
        self._fov_time = self._go_time = 0.0
        self._next_plan_t = -math.inf
        self.lock = ApproachLock()
        prm = self.settings.planner
        self._arrival = ArrivalDetector(prm.capture_pos_tol_m, prm.capture_vel_tol_mps)
        self._maybe_plan(force=True)
        msg = (f"Let's go at t = {self.t_now:.2f} s: closed loop, EKF keeps tracking" if self.settings.closed_loop
               else f"Let's go at t = {self.t_now:.2f} s: EKF frozen, following the 60 s prediction")
        self._note(msg)
        return msg

    def resume_after_arrival(self) -> str:
        """Resume flight after pausing at the follow point breakpoint without auto-pausing again."""
        if not self.arrived:
            raise ValueError("the drone has not stopped at the follow point")
        self.arrived = False
        self._arrival_released = True
        self.finished = self.t1 is not None and self.t_now >= self.t1 - 1e-9
        msg = f"t = {self.t_now:.2f} s: resumed -> " + self._begin_behavior()
        return msg

    def _enter_hover(self) -> None:
        self.phase = PHASE_HOVER
        self._hover_at = self.t_now
        self.plan = brake_plan(self.drone, self.settings.planner)
        self.plan_error = ""
        self.plan_version += 1
        self._note(f"t = {self.t_now:.2f} s: prediction exhausted -> braking and hovering")

    # --- Parameters ---
    def set_param(self, path: str, value) -> None:
        if path == "after_approach":                       # Validate behavior name before storing
            check_behavior(value)
        if path == "planner.cam_tilt_deg":                 # Manual camera pitch edit disables auto-tilt
            self.settings = replace(self.settings, auto_cam_tilt=False)
        self.settings = set_path(self.settings, path, value)
        if path == "cam_focal_ff_mm":                      # Recompute horizontal/vertical FOV from focal length
            self.settings = apply_cam_focal(self.settings)
        if path.startswith("planner.") or path in ("auto_cam_tilt", "cam_focal_ff_mm"):
            self.settings = apply_auto_cam(self.settings)
        root = path.split(".")[0]
        if root == "tracker":
            self._dirty_tracker = True
        elif root in ("bias_sigma_pos_m", "bias_sigma_vel_mps", "v_max_mps"):
            self._dirty_predict = True
        else:
            self._dirty_plan = True
            if path.startswith("drone."):                  # Reposition waiting drone before Let's go
                self._place_drone_if_idle()

    def get_param(self, path: str):
        return get_path(self.settings, path)

    def set_tracker_config(self, cfg: TrackerConfig) -> None:
        self.settings = replace(self.settings, tracker=cfg)
        self._dirty_tracker = True

    @property
    def dirty(self) -> bool:
        return self._dirty_tracker or self._dirty_predict or self._dirty_plan

    def apply_pending(self) -> bool:
        """Apply dirty settings by rebuilding filters, replaying measurements to t_now, and replanning."""
        if not self.dirty:
            return False
        if (self._dirty_tracker or self._dirty_predict) and self.phase != PHASE_TRACKING:
            self._note("EKF/predictor settings are frozen after Let's go; they apply after Reset")
            self._dirty_tracker = self._dirty_predict = False
        if self._dirty_tracker or self._dirty_predict:
            self._make_filters()
            self.events.clear(); self._xy_meas.clear(); self._xy_gated.clear(); self._track.clear()
            self.n_meas = self.n_gated = self.n_oosm = self.n_partial = 0
            if self.source is not None:
                self.source.reset()
                self._ingest(self.source.poll(self.t_now))
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._maybe_predict(force=True)
        self._maybe_plan(force=True)
        return True

    # --- Time stepping ---
    def advance(self, dt_s: float) -> None:
        if self.source is None or self.arrived:            # Paused at arrival; reset or rewind to continue
            return
        t_target = self.t_now + max(dt_s, 0.0)
        if self.t1 is not None:
            t_target = min(t_target, self.t1)
        go = self._go_at
        if self.phase == PHASE_TRACKING and go is not None and self.t_now < go - 1e-9 and go <= t_target + 1e-9:
            self._step_to(go)                              # Replay Let's go at the recorded timestamp during seek
            if self.tracker.initialized:
                self.lets_go()
        self._step_to(t_target)

    def _step_to(self, t_target: float) -> None:
        if self._lp_running and t_target - self.t_now > LP_FRAME_DT_S + 1e-9:   # Substep LAST_PHASE at camera frame rate
            while self.t_now < t_target - 1e-9 and self._lp_running and not self.arrived:
                self._step_to(min(self.t_now + LP_FRAME_DT_S, t_target))
            if self.t_now < t_target - 1e-9:
                self._step_to(t_target)
            return
        t_prev = self.t_now
        ms = self.source.poll(math.inf if self.source.open_ended else t_target)
        if self.source.open_ended and ms:
            t_target = max(t_target, max(arrival_time(m) for m in ms))
        self._ingest(ms)
        self.t_now = t_target
        self._move_drone()
        self._feed_behavior()
        self._maybe_predict()
        self._maybe_plan()
        self._record_track()
        self._update_true_metrics(self.t_now - t_prev)
        self._update_arrival()
        if self.phase == PHASE_GO and not math.isnan(self.t_arrive_pred) and not self.arrived \
                and not self._arrival_released:                # Breakpoint: first arrival at follow point
            if self.settings.stop_at_arrival:                  # Auto-pause after approach
                self.arrived = self.finished = True
                self._note(f"t = {self.t_now:.2f} s: ARRIVED at the follow point {self.t_arrive_pred:.2f} s after Let's go "
                           f"({self.d_follow_pred:.1f} m from it) -> simulation stopped")
            else:
                self._arrival_released = True
                self._note(f"t = {self.t_now:.2f} s: ARRIVED at the follow point {self.t_arrive_pred:.2f} s after Let's go "
                           f"(no auto-pause) -> " + self._begin_behavior())
        if self.t1 is not None and self.t_now >= self.t1 - 1e-9:
            self.finished = True
        self.draw_serial += 1

    def seek(self, t_s: float) -> None:
        """Deterministically seek to t_s by replaying from t0."""
        t_s = float(np.clip(t_s, self.t0, self.t1 if self.t1 is not None else t_s))
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._reset_runtime()
        self._ff = True
        try:
            step = 0.25
            while self.t_now < t_s - 1e-9 and not self.arrived:        # Stop replay at arrival breakpoint
                self.advance(min(step, t_s - self.t_now))
        finally:
            self._ff = False
        self._maybe_predict(force=True)
        self._maybe_plan(force=True)

    # --- Internal helpers ---
    def _ingest(self, ms: List[Measurement]) -> None:
        if self._frozen_mode:                              # Open-loop post-Go: ignore incoming measurements
            self.n_ignored += len(ms)
            return
        for m in ms:
            try:
                enu = m.to_enu(self.frame)
                info = self.tracker.update(enu)
            except ValueError as e:                      # Drop invalid or mixed-clock measurements
                self._note(f"dropped measurement t={m.t_meas_s:.3f}: {e}")
                continue
            self.n_meas += 1
            self.n_gated += info.status == "gated"
            self.n_partial += info.status == "partial"
            self.n_oosm += bool(info.oosm)
            self.last_status = info.status
            if enu.pos_en is not None:
                self.meas_pos = np.array([enu.pos_en[0], enu.pos_en[1], np.nan if enu.up is None else enu.up], float)
            if enu.vel_en is not None:
                self.meas_vel = np.array([enu.vel_en[0], enu.vel_en[1], np.nan if enu.vel_up is None else enu.vel_up], float)
            xy = None if enu.pos_en is None else (float(enu.pos_en[0]), float(enu.pos_en[1]))
            if xy is not None:
                up = math.nan if enu.up is None else float(enu.up)
                (self._xy_gated if info.status == "gated" else self._xy_meas).append((xy[0], xy[1], up))
            self.events.append(MeasEvent(
                t_rx_s=arrival_time(m), t_meas_s=m.t_meas_s, delay_s=arrival_time(m) - m.t_meas_s,
                e_m=xy[0] if xy else math.nan, n_m=xy[1] if xy else math.nan,
                status=info.status, nis=math.nan if info.nis is None else info.nis, oosm=bool(info.oosm)))
            self.log_version += 1

    def _note(self, s: str) -> None:
        self.messages.append(s)
        del self.messages[:-50]

    def _move_drone(self) -> None:
        """Advance the ideal simulated drone along the latest plan (stationary before Let's go)."""
        if self.plan is not None and self.phase != PHASE_TRACKING:
            p, v, yaw = self.plan.at(self.t_now)
            self.drone = DroneState(self.t_now, p, v, yaw, self.plan.acc_at(self.t_now))
            self._drone_hist.append((float(p[0]), float(p[1]), float(p[2])))
        else:
            self.drone.t_s = self.t_now

    @property
    def _lp_running(self) -> bool:
        return self.phase == PHASE_GO and self.behavior.active == BEHAVIOR_LAST_PHASE and not self.behavior.finished

    def _feed_behavior(self) -> None:
        """Feed ideal drone state and (during LAST_PHASE) noiseless truth-based bboxes to BehaviorRunner."""
        if self.phase == PHASE_TRACKING or body_axes is None:
            return
        d, prm = self.drone, self.settings.planner
        a = d.a_enu if d.a_enu is not None else np.zeros(3)
        xb, yb, zb = body_axes(a[None, :], drag_accel(d.v_enu[None, :], prm.drag_per_m, prm.drag_lin_per_s), np.array([d.yaw_rad]))
        R = np.column_stack([xb[0], yb[0], zb[0]])
        self.behavior.add_state(self.t_now, d.p_enu, d.v_enu, R_to_quat_xyzw(R))
        if not (self.phase == PHASE_GO and self.behavior.impl_running) or self.truth is None:
            return
        tn = float(np.clip(self.t_now, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tn])
        car = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
        if self.behavior.add_detection(ideal_detection(self.t_now, d.p_enu, R, car, prm, LP_IDEAL_TARGET_SIZE_M)):
            self._next_plan_t = -math.inf

    def _update_arrival(self) -> None:
        """Detect first arrival at the follow point for predicted (ArrivalDetector) and ground-truth targets."""
        if self.phase == PHASE_TRACKING or self.frozen is None or follow_reference is None:
            return
        prm, t, h = self.settings.planner, self.t_now, self.t_now - self._go_at
        p, v = self.drone.p_enu, self.drone.v_enu
        car, car0 = (self.frozen.table_until(t + 1.0), self.frozen.car0) if self._frozen_mode else (self.pred, self.estimate())
        if car is None or car0 is None:
            return
        T = follow_reference(car, car0, prm, np.array([t - 0.05, t, t + 0.05]))
        self.d_follow_pred = float(np.linalg.norm(p - T[1]))
        if self._arrival is None:
            self._arrival = ArrivalDetector(prm.capture_pos_tol_m, prm.capture_vel_tol_mps)
        dv = float(np.linalg.norm(v - achievable_velocity((T[2] - T[0]) / 0.1, prm)))
        if math.isnan(self.t_arrive_pred) and self._arrival.update(h, self.d_follow_pred, dv):   # Capture or steady-follow arrival
            self.t_arrive_pred = h
        if self.truth is None:
            return
        tn = float(np.clip(t, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tn])
        i = int(np.clip(np.searchsorted(self.truth.t_s, tn), 0, len(self.truth.t_s) - 1))
        psi = float(self.truth.psi_rad[i])
        c, sn = math.cos(psi), math.sin(psi)
        Tt = np.array([g["pE_m"][0] + c * prm.offset_dx_m - sn * prm.offset_dy_m,
                       g["pN_m"][0] + sn * prm.offset_dx_m + c * prm.offset_dy_m, g["pU_m"][0] + prm.offset_h_m])
        vt = np.array([g["vE_mps"][0], g["vN_mps"][0], g["vU_mps"][0]])
        self.d_follow_true = float(np.linalg.norm(p - Tt))
        if math.isnan(self.t_arrive_true) and self.d_follow_true <= prm.capture_pos_tol_m and \
                np.linalg.norm(v - achievable_velocity(vt, prm)) <= prm.capture_vel_tol_mps:
            self.t_arrive_true = h

    def _update_true_metrics(self, dt: float) -> None:
        """Update ground-truth distance and camera FOV coverage metrics after Let's go."""
        if self.phase == PHASE_TRACKING or self.truth is None:
            return
        tn = float(np.clip(self.t_now, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tn])
        car = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
        self.d_true_now = float(np.linalg.norm(self.drone.p_enu - car))
        self.d_true_min = self.d_true_now if math.isnan(self.d_true_min) else min(self.d_true_min, self.d_true_now)
        if camera_margins is not None:
            a = self.drone.a_enu if self.drone.a_enu is not None else np.zeros(3)
            m = camera_margins(self.drone.p_enu[None, :], self.drone.v_enu[None, :], a[None, :],
                               np.array([self.drone.yaw_rad]), car[None, :], self.settings.planner)
            self.in_fov_now = bool(m[0] >= 0.0)
            self._go_time += dt
            self._fov_time += dt if self.in_fov_now else 0.0

    @property
    def fov_fraction(self) -> float:
        return self._fov_time / self._go_time if self._go_time > 0 else math.nan

    def _record_track(self) -> None:
        if not self._live:                                 # No new EKF estimates in open-loop mode after Let's go
            return
        est = self.estimate()
        if est is not None and (not self._track or self.t_now - self._track[-1][0] >= 0.1 - 1e-9):
            self._track.append((self.t_now, float(est.p_enu[0]), float(est.p_enu[1]), float(est.p_enu[2])))

    @property
    def _frozen_mode(self) -> bool:
        """True after Let's go in open-loop mode (EKF and prediction frozen)."""
        return self.phase != PHASE_TRACKING and not self.settings.closed_loop

    @property
    def _live(self) -> bool:
        """True while EKF and predictor remain active (tracking, or closed-loop go)."""
        return self.phase == PHASE_TRACKING or (self.phase == PHASE_GO and self.settings.closed_loop)

    def _target(self):
        """Return (ENUPrediction, CarState) currently tracked by the drone, or None."""
        if self._frozen_mode:
            return self.frozen.at(self.t_now) if self.frozen is not None else None
        if self.pred is None:
            return None
        car0 = self.estimate()
        return None if car0 is None else (self.pred, car0)

    def estimate(self) -> Optional[CarState]:
        """Return current target CarState from EKF (or frozen prediction after open-loop Let's go)."""
        if self._frozen_mode and self.frozen is not None:
            return self.frozen.state_at(self.t_now)       # Includes constant-velocity extrapolation past frozen table
        tr = self.tracker
        if not tr.initialized:
            return None
        ekf = tr.ekf
        t = max(self.t_now, ekf.t)
        x, P = ekf.state_at(t)
        z, _ = ekf.pos_vel(x, P)
        up, vup = 0.0, 0.0
        if tr.alt.initialized:
            xa, _ = tr.alt.state_at(max(t, tr.alt.t))
            up, vup = float(xa[0]), float(xa[1])
        hd = ekf.model.heading(x)
        return CarState(t_s=t, p_enu=np.array([z[0], z[1], up]), v_enu=np.array([z[2], z[3], vup]),
                        psi_rad=math.nan if hd is None else float(hd))

    def _maybe_predict(self, force: bool = False) -> None:
        period = FF_PERIOD_S if self._ff else 1.0 / max(self.settings.predict_rate_hz, 1e-3)
        if not self._live:                                 # Prediction frozen (open-loop) or hovering
            return
        if not self.tracker.initialized:
            self.pred = self.table = None
            return
        if not force and self.t_now < self._next_pred_t:
            return
        self.pred = self.predictor.predict_enu(self.tracker, self.t_now)
        self.table = self.predictor.to_table(self.pred, self.frame)
        self.pred_version += 1
        self._next_pred_t = self.t_now + period
        self._compute_errors()

    def _begin_behavior(self) -> str:
        """Activate the selected post-approach behavior and trigger immediate replanning."""
        self.behavior.select(self.settings.after_approach)
        msg = self.behavior.begin(self.t_now)
        self._next_plan_t = -math.inf
        self._note(msg)
        return msg

    def _maybe_plan(self, force: bool = False) -> None:
        if self.phase == PHASE_HOVER:
            if force:                                       # Recompute braking plan on parameter change during hover
                self.plan = brake_plan(self.drone, self.settings.planner)
                self.plan_version += 1
            return
        if self.phase == PHASE_GO:
            tgt = self._target()
            if tgt is None:
                if self._frozen_mode:                       # Only reached when FrozenTarget.extend is False
                    self._enter_hover()
                return
            if self._frozen_mode and not self._past_table_noted and self.frozen.past_table(self.t_now):
                self._past_table_noted = True
                self._note(f"t = {self.t_now:.2f} s: frozen 60 s prediction used up -> keep following "
                           f"(constant-velocity extrapolation, uncertainty growing)")
        elif self.pred is None:
            return
        period = FF_PERIOD_S if self._ff else 1.0 / max(self.settings.plan_rate_hz, 1e-3)
        bp = self.behavior.plan_period_s if self.phase == PHASE_GO else None
        if bp is not None:                                     # LAST_PHASE uses its own ~20 Hz planning period even during seek
            period = bp
        if not force and self.t_now < self._next_plan_t:
            return
        locking = self.phase == PHASE_GO and self._frozen_mode and self.settings.lock_approach
        if locking and not force:
            n_ab = self.lock.n_aborts
            if self.lock.hold(self.plan, replace(self.drone, t_s=self.t_now)):
                self._next_plan_t = self.t_now + period
                return                                         # Approach trajectory locked: skip replanning
            if self.lock.n_aborts != n_ab:
                self._note(self.lock.last_abort)
        elif force:
            self.lock.reset()                                  # Reset approach lock on parameter change or Let's go
        pred, car0 = tgt if self.phase == PHASE_GO else (self.pred, self.estimate())
        follow = lambda: self.planner.plan(self.drone, pred, car0, self.settings.planner)   # noqa: E731 — default follow planner
        try:
            if self.phase == PHASE_GO and self.behavior.active is not None:      # Post-breakpoint behavior active
                ctx = self.behavior.context(self.t_now, self.drone, pred, car0, self.settings.planner, self.plan)
                if self.behavior.check_done(ctx):
                    for n_ in self.behavior.pop_notes():
                        self._note(n_)
                    self._note(f"t = {self.t_now:.2f} s: LAST_PHASE done -> brake + hover")
                    self._enter_hover()
                    return
                self.plan = self.behavior.plan(ctx, follow)
                for n_ in self.behavior.pop_notes():
                    self._note(n_)
            else:
                self.plan = follow()
            self.plan_error = ""
        except Exception as e:                                # Catch planner errors so the GUI remains responsive
            self.plan_error = f"{type(e).__name__}: {e}"
        self.plan_version += 1
        self._next_plan_t = self.t_now + period
        if locking and not self.plan_error and self.lock.offer(self.plan, self.t_now):
            self._note(f"t = {self.t_now:.2f} s: approach locked until the rendezvous at t = {self.lock.t_until_s:.2f} s")

    def _compute_errors(self) -> None:
        self._err_pairs, self._err_by_h, self._err_up_by_h = None, {}, {}
        tr, pred = self.truth, self.pred
        if tr is None or pred is None:
            return
        pairs, errs, errs_up = [], {}, {}
        for h in ERR_HORIZONS_S:
            k = int(round(h / (pred.t_s[1] - pred.t_s[0]))) - 1
            th = pred.t_ref_s + h
            if 0 <= k < len(pred) and tr.t0_s <= th <= tr.t1_s:
                g = tr.at([th])
                q = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
                p = pred.p_enu[k]
                pairs.append([p, q])
                errs[h] = float(np.hypot(*(p[:2] - q[:2])))            # Horizontal error [m]
                errs_up[h] = float(p[2] - q[2])                         # Signed vertical error (predicted - truth) [m]
            else:
                errs[h] = errs_up[h] = math.nan
        self._err_by_h, self._err_up_by_h = errs, errs_up
        self._err_pairs = np.array(pairs) if pairs else None

    # --- GUI snapshot ---
    def snapshot(self) -> FrameSnapshot:
        s = FrameSnapshot(
            t_now_s=self.t_now, t0_s=self.t0, t1_s=self.t1, source_name=self.source.name if self.source else "",
            has_truth=self.truth is not None, tracking=self.tracker.initialized, finished=self.finished, arrived=self.arrived, t_hover_s=self._hover_at,
            pred=self.pred, table=self.table, pred_version=self.pred_version, plan=self.plan,
            plan_version=self.plan_version, log_version=self.log_version, plan_error=self.plan_error,
            last_status=self.last_status, err_pairs=self._err_pairs, err_by_h=dict(self._err_by_h),
            err_up_by_h=dict(self._err_up_by_h),
            phase=self.phase, closed_loop=bool(self.settings.closed_loop), t_go_s=self._go_at if self.phase != PHASE_TRACKING else math.nan,
            t_end_s=self.frozen.t_end_s if self.frozen is not None and self._frozen_mode else math.nan,
            d_true_now_m=self.d_true_now, d_true_min_m=self.d_true_min, in_fov_now=self.in_fov_now,
            fov_fraction=self.fov_fraction, n_ignored=self.n_ignored,
            meas_pos=self.meas_pos.copy(), meas_vel=self.meas_vel.copy(),
            t_arrive_pred_s=self.t_arrive_pred, t_arrive_true_s=self.t_arrive_true,
            d_follow_pred_m=self.d_follow_pred, d_follow_true_m=self.d_follow_true,
            base_enu=self.base_enu.copy(), base_name=self.base_name,
            active_model=self.tracker.active_model if self.tracker.initialized else "",
            model_probs=dict(self.tracker.mode_probs) if self.tracker.auto else {},
        )
        if self._frozen_mode and self.frozen is not None:     # Open-loop post-Go: show remaining frozen prediction from t_now
            tgt = self.frozen.at(self.t_now)
            s.pred = tgt[0] if tgt is not None else None
        self._plan_display(s)
        # --- Ground truth ---
        if self.truth is not None and self._truth_disp is not None:
            td = self._truth_disp
            i = int(np.searchsorted(td[:, 0], self.t_now, side="right"))
            tn = float(np.clip(self.t_now, self.truth.t0_s, self.truth.t1_s))
            g = self.truth.at([tn])
            now = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
            s.truth_path = np.vstack([td[:i, 1:4], now]) if i > 0 else now[None, :]
            s.truth_now = now
            s.truth_vel_now = np.array([g["vE_mps"][0], g["vN_mps"][0], g["vU_mps"][0]])
            tf = tn + np.arange(0.0, 60.01, 1.0)
            tf = tf[tf <= self.truth.t1_s]
            if tf.size > 1:
                gf = self.truth.at(tf)
                s.truth_future = np.column_stack([gf["pE_m"], gf["pN_m"], gf["pU_m"]])
        if self._track:
            s.track_path = np.asarray(self._track)[:, 1:4]
        # --- Current estimate ---
        est = self.estimate()
        if est is not None:
            s.est_pos, s.est_vel, s.est_psi = est.p_enu, est.v_enu, est.psi_rad
            if self._live:
                _, Pz = self.tracker.ekf.pos_vel(*self.tracker.ekf.state_at(max(self.t_now, self.tracker.ekf.t)))
                s.est_sigma_pos = np.sqrt(np.clip(np.diag(Pz)[:2], 0, None))
            if s.truth_now is not None:
                s.est_err_now_m = float(np.hypot(*(est.p_enu[:2] - s.truth_now[:2])))
                s.est_err_up_now_m = float(est.p_enu[2] - s.truth_now[2])
        if self._xy_meas:
            s.meas_xy = np.asarray(self._xy_meas)
        if self._xy_gated:
            s.gated_xy = np.asarray(self._xy_gated)
        # --- Drone ---
        s.drone_pos, s.drone_vel, s.drone_yaw = self.drone.p_enu.copy(), self.drone.v_enu.copy(), self.drone.yaw_rad
        s.drone_path = np.asarray(self._drone_hist)
        s.recent_events = list(self.events)
        s.stats = {"n_meas": self.n_meas, "n_gated": self.n_gated, "n_oosm": self.n_oosm, "n_partial": self.n_partial}
        return s

    def _plan_display(self, s: FrameSnapshot) -> None:
        """Clip displayed plan to t_ref + display_horizon_s and append follow-reference extension if shorter."""
        if self.plan is None or s.pred is None:
            return
        t_end = s.pred.t_ref_s + self.display_horizon_s
        s.plan_t_end_s = t_end
        t_last = float(self.plan.t_s[-1])
        if self.phase == PHASE_HOVER or follow_reference is None or t_last >= t_end - 1e-6:
            return
        if self.phase == PHASE_GO:
            tgt = self._target()
            if tgt is None:
                return
            car, car0 = tgt
        else:
            car, car0 = self.pred, self.estimate()
        if car0 is None:
            return
        tt = np.append(np.arange(t_last, t_end, 0.25), t_end)
        try:
            ref = follow_reference(car, car0, self.settings.planner, tt)
        except ValueError:                                 # Prediction table too short for spline construction
            return
        s.plan_ext = np.vstack([self.plan.p_enu[-1], ref])

    # --- File export ---
    def export_prediction(self, path: Path) -> None:
        if self.table is None:
            raise ValueError("no prediction table yet (EKF not initialised)")
        write_csv(self.table, path)

    def export_plan(self, path: Path) -> None:
        if self.plan is None:
            raise ValueError("no plan yet")
        self.plan.to_csv(path, self.frame)

    def close(self) -> None:
        if self.source is not None:
            self.source.close()
