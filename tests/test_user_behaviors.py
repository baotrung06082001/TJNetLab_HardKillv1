import numpy as np

from core.planner_api import PlanTable
from sim.follow_film_sim import SimCfg, simulate
from user_behaviors.simple_follow import SimpleFollow


def test_simple_follow_template_holds_zoom_size_and_centres_bbox():
    br, L = simulate(SimCfg(T=50.0, zoom=lambda t: 0.10, behavior_factory=SimpleFollow))
    vf = br.last_phase
    assert isinstance(vf, SimpleFollow) and vf.mode == "track"
    t = L[:, 0]
    m = t > 30.0
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    assert abs(np.median(L[m, 16]) / 0.10 - 1.0) < 0.15          # bbox height matches zoom
    assert np.percentile(np.abs(L[m, 14]), 90) < 20.0              # horizontal center error (px)
    assert np.percentile(np.abs(L[m, 15]), 90) < 20.0              # vertical center error (px)
    assert L[m, 18].max() == 0 and r.min() > 2.0


def test_simple_follow_holds_velocity_when_bbox_lost():
    br, L = simulate(SimCfg(T=30.0, zoom=lambda t: 0.10, behavior_factory=SimpleFollow,
                            force_lost=lambda t: 20.0 <= t < 23.0))
    t = L[:, 0]
    assert L[(t > 21.0) & (t < 23.0), 18].min() == 1               # enters HOLD when bbox is lost
    assert br.last_phase.mode == "track"                           # reacquires afterward
    assert isinstance(br.plan(br.context(t[-1], None, None, None, SimCfg().prm, None, 0.1), lambda: None), PlanTable)


def _zoom_dash(t):
    return 0.03 if t < 25.0 else (0.015 if t < 45.0 else 0.03)       # 3% -> zoom out to 1.5% -> back to 3% (triggers ACCEL catch-up)


def test_simple_follow_accel_holds_heading_altitude_and_brakes_at_follow_point():
    from user_behaviors.simple_follow import make_simple_follow_accel
    rec = []

    def on(t, br):
        vf = br.last_phase
        if vf is not None and vf.accel_on:
            rec.append((t, vf.yaw_hold))

    br, L = simulate(SimCfg(T=70.0, zoom=_zoom_dash, behavior_factory=make_simple_follow_accel, on_step=on))
    vf = br.last_phase
    t = L[:, 0]
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    sp = np.linalg.norm(L[:, 4:6], axis=1)
    acc = np.array([x[0] for x in rec])
    assert vf.n_accel == 2 and ((acc < 6.0).any() and (acc > 45.0).any())   # initial catch-up and after 1.5% -> 3% zoom step
    assert sp.max() > 17.0                                                   # genuinely accelerates above 14 m/s target
    m = np.isin(np.round(t, 2), np.round(acc, 2))
    assert np.ptp(L[m, 3]) < 0.3                                             # holds altitude during ACCEL
    assert np.ptp(np.unwrap(L[m & (t > 45.0), 13])) < 0.02                   # holds heading (yaw change < ~1 deg)
    assert r.min() > 0.8 * vf.K / 0.03 and abs(r[t > 60.0].mean() - vf.K / 0.03) < 2.0   # brakes at follow point without overshoot
    assert np.nanpercentile(np.abs(L[t > 10.0, 14]), 90) < 5.0


def test_simple_follow_accel_learns_fc_yaw_offset_then_accelerates():
    from user_behaviors.simple_follow import make_simple_follow_accel
    br, L = simulate(SimCfg(T=70.0, zoom=_zoom_dash, behavior_factory=make_simple_follow_accel, yaw_fc_bias_deg=-3.0))
    assert br.last_phase.n_accel >= 1                                        # yaw integral centers bbox and enables ACCEL
    assert np.nanpercentile(np.abs(L[L[:, 0] > 30.0, 14]), 90) < 10.0


def test_pn_interceptv3_lever_arm_cancels_pitch_parallax():
    import math
    from core.behavior import BehaviorContext, StateHistory
    from core.camera_mount import camera_axes_R, mount_kw
    from core.planner_api import CarState, DroneState, PlannerParams
    from core.visual import focal_px
    from user_behaviors.pn_interceptv3 import PNIntercept, PNInterceptConfig

    prm = PlannerParams(fov_h_deg=52.62, fov_v_deg=40.70, cam_tilt_deg=0.0, cam_gimbal=True)
    W, H = 1440.0, 1080.0
    fx, fy = focal_px(W, H, prm.fov_h_deg, prm.fov_v_deg)

    # Drone pitched 66 deg nose-down flying West (yaw = pi); cam_link (+0.09 m along x_b) hangs 8.2 cm below CG.
    pitch = math.radians(66.0)
    # FLU->ENU quaternion for Rz(pi) @ Ry(+pitch)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    # qz(pi) = (0, 0, 1, 0); qy(pitch) = (0, sp, 0, cp) -> q = qz * qy = (-sp, 0, cp, 0)
    q_xyzw = (-sp, 0.0, cp, 0.0)
    st_hist = StateHistory()
    p_drone = np.array([10.0, 0.0, 100.0])
    v_drone = np.array([-30.0, 0.0, 0.0])
    st_hist.add(1.0, p_drone, v_drone, q_xyzw)
    st = st_hist.latest()
    assert st is not None

    # Target at exact same CG altitude (z = 100.0 m), 5.0 m ahead West -> camera sees it slightly UP.
    p_tgt = np.array([5.0, 0.0, 100.0])
    p_cam = p_drone + st.R_body @ np.array([0.09, 0.0, 0.0])
    d_cam = p_tgt - p_cam
    axes = camera_axes_R(st.R_body, prm.cam_tilt_deg, **mount_kw(prm))
    cx_ray, cy_ray, cz_ray = float(d_cam @ axes[0]), float(d_cam @ axes[1]), float(d_cam @ axes[2])
    # In camera_axes_R: axes[0]=forward, axes[1]=left, axes[2]=up -> u = W/2 - fx*(y/x), v = H/2 - fy*(z/x)
    u_px = 0.5 * W - fx * (cy_ray / cx_ray)
    v_px = 0.5 * H - fy * (cz_ray / cx_ray)
    assert v_px < 0.5 * H - 15.0  # Raw camera image sees target noticeably above center due to lever-arm parallax

    det = dict(t=1.0, state="TRACK", bbox=[u_px - 30, v_px - 20, u_px + 30, v_px + 20], width=W, height=H, conf=0.9)
    ctx = BehaviorContext(
        t_now_s=1.0, t_breakpoint_s=0.0,
        drone=DroneState(t_s=1.0, p_enu=p_drone, v_enu=v_drone, yaw_rad=math.pi),
        target_pred=None,
        target_now=CarState(t_s=1.0, p_enu=p_tgt, v_enu=np.array([-14.0, 0.0, 0.0]), psi_rad=math.pi),
        prm=prm, follow_plan=None, detections=(det,), states=st_hist,
    )

    # Zero aim bias -> lever-arm compensation cancels pitch parallax cleanly (u_hat[2] ~ 0)
    pn_zero = PNIntercept(PNInterceptConfig(aim_z_bias_m=0.0))
    pn_zero.plan(ctx)
    u_hat_zero, _, _, _ = pn_zero.kf.predict_at(1.0)
    assert abs(float(u_hat_zero[2])) < 2e-3

    # Default negative aim_z_bias_m -> pulls CG aim ray slightly downward into target core
    pn_bias = PNIntercept(PNInterceptConfig(aim_z_bias_m=-0.08))
    pn_bias.plan(ctx)
    u_hat_bias, _, _, _ = pn_bias.kf.predict_at(1.0)
    assert float(u_hat_bias[2]) < -0.01


def test_pn_interceptv3_far_dropout_stays_in_pn_track():
    import math
    from core.behavior import BehaviorContext, StateHistory
    from core.planner_api import CarState, DroneState, PlannerParams
    from user_behaviors.pn_interceptv3 import PNIntercept, PNInterceptConfig

    prm = PlannerParams(fov_h_deg=52.62, fov_v_deg=40.70, cam_tilt_deg=0.0, cam_gimbal=True)
    st_hist = StateHistory()
    p_drone = np.array([30.0, 0.0, 100.0])
    v_drone = np.array([-24.0, 0.0, 0.0])
    q_west = (0.0, 0.0, 1.0, 0.0)
    st_hist.add(1.0, p_drone, v_drone, q_west)
    st_hist.add(1.2, p_drone + v_drone * 0.2, v_drone, q_west)
    st_hist.add(1.6, p_drone + v_drone * 0.6, v_drone, q_west)

    pn = PNIntercept(PNInterceptConfig(lost_after_s=0.10, far_lost_hold_s=0.40))
    det = dict(t=1.0, state="TRACK", bbox=[710.0, 535.0, 730.0, 545.0], width=1440.0, height=1080.0, conf=0.8)
    tgt1 = CarState(t_s=1.0, p_enu=np.array([0.0, 0.0, 100.0]), v_enu=np.array([-14.0, 0.0, 0.0]), psi_rad=math.pi)
    ctx1 = BehaviorContext(1.0, 0.0, DroneState(1.0, p_drone, v_drone, math.pi), None, tgt1, prm, None, (det,), st_hist)
    pn.plan(ctx1)
    assert pn.mode == "pn_track"

    # 0.20 s gap at far range (r ~ 30 m): must remain in pn_track via open-loop KF prediction (no false hold)
    ctx2 = BehaviorContext(1.2, 0.0, DroneState(1.2, p_drone + v_drone * 0.2, v_drone, math.pi), None, tgt1, prm, None, (), st_hist)
    pn.plan(ctx2)
    assert pn.mode == "pn_track"

    # 0.60 s gap (> far_lost_hold_s) at far range: drops safely to hold
    ctx3 = BehaviorContext(1.6, 0.0, DroneState(1.6, p_drone + v_drone * 0.6, v_drone, math.pi), None, tgt1, prm, None, (), st_hist)
    pn.plan(ctx3)
    assert pn.mode == "hold"


def test_pn_interceptv3_offline_tail_chase_hits_target_without_skimming_high():
    from user_behaviors.pn_interceptv3 import PNIntercept, PNInterceptConfig

    # Offline closed-loop test: drone starts 30 m behind 14 m/s target with +0.8 m initial altitude offset
    # and +0.6 m lateral offset (zero camera lever-arm in follow_film_sim point camera model).
    cfg = SimCfg(
        T=10.0,
        r0=30.0,
        v_t=14.0,
        dz0=0.8,
        lat0=0.6,
        behavior_factory=lambda: PNIntercept(PNInterceptConfig(cam_offset_body_m=(0.0, 0.0, 0.0), aim_z_bias_m=0.0)),
    )
    br, L = simulate(cfg)
    dp = L[:, 7:10] - L[:, 1:4]
    d3d = np.linalg.norm(dp, axis=1)
    idx = int(np.argmin(d3d))
    assert d3d[idx] < 0.35
    assert abs(dp[idx, 2]) < 0.15
    assert br.last_phase.mode in ("locked_coast", "blind_coast", "done")
