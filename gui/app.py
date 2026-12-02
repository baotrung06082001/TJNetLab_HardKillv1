from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = "straight_long"         # start-up scenario (straight road; with the default target: towards the BS)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python3 -m gui", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dataset")
    ap.add_argument("--meas")
    ap.add_argument("--truth")
    ap.add_argument("--origin", default=str(ROOT / "configs" / "origin.json"))
    ap.add_argument("--autostart", action="store_true")
    ap.add_argument("--no-splash", action="store_true", help="do not show the start-up splash screen")
    ap.add_argument("--shot")
    ap.add_argument("--shot-t", type=float, default=20.0)
    ap.add_argument("--go-at", type=float, default=None, help="press “Let's go” automatically at this time [s]")
    ap.add_argument("--shot-tab", choices=("2d", "3d"), default="2d")
    ap.add_argument("--gazebo", action="store_true")
    ap.add_argument("--gz-window", action="store_true")
    ap.add_argument("--rviz", action="store_true")
    ap.add_argument("--no-sitl-safe", action="store_true")
    ap.add_argument("--vehicle", choices=("iris", "ksisr"), default="iris")
    from sim.gazebo_targets import TARGETS
    ap.add_argument("--gz-target", choices=tuple(TARGETS.keys()), default="iris")
    ap.add_argument("--gz-go-after", type=float, default=-1.0)
    ap.add_argument("--gz-stop-after", type=float, default=0.0)
    ap.add_argument("--quit-on-stop", action="store_true")
    ap.add_argument("--gz-resume-after", type=float, default=-1.0)
    ap.add_argument("--gz-follow-s", type=float, default=None)
    ap.add_argument("--gz-log-dir", default=None)
    ap.add_argument("--go-dist", type=float, default=None)
    ap.add_argument("--target", default=None, help="E,N,U[,PSI_deg[,V_max_mps]]")
    ap.add_argument("--param", action="append", default=[], metavar="PATH=VALUE")
    return ap


def parse_target(text: str) -> dict:
    v = [float(x) for x in text.split(",")]
    if not 3 <= len(v) <= 5:
        raise ValueError("--target requires E,N,U[,PSI[,V]]")
    kw = dict(override_start=True, start_frame="enu", e_m=v[0], n_m=v[1], u_m=v[2])
    if len(v) > 3:
        kw["psi_deg"] = v[3]
    if len(v) > 4:
        kw["v_max_mps"] = v[4]
    return kw


def parse_param(text: str):
    import yaml
    path, sep, val = text.partition("=")
    if not sep or not path.strip():
        raise ValueError(f"--param requires PATH=VALUE, got {text!r}")
    v = yaml.safe_load(val)
    return path.strip(), (float(v) if isinstance(v, int) and not isinstance(v, bool) else v)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from PySide6.QtWidgets import QApplication
    from core.geo import GeoFrame

    from .main_window import MainWindow
    from .session import Session

    from . import branding

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(branding.APP_NAME)
    app.setApplicationVersion(branding.APP_VERSION)
    app.setWindowIcon(branding.app_icon())
    splash = None if (args.shot or args.no_splash) else branding.make_splash()
    if splash is not None:
        splash.show()
        app.processEvents()
    branding.splash_message(splash, "Loading tracker and planner…")
    app.processEvents()
    sess = Session(ROOT, frame=GeoFrame.from_json(args.origin))
    warm = getattr(sess.planner, "warmup", None)
    if warm is not None:
        branding.splash_message(splash, "Compiling the SOCP planner…")
        app.processEvents()
        warm(sess.settings.planner)              # first plan no longer pays the ~0.3–1 s compile time
    branding.splash_message(splash, "Building the user interface…")
    app.processEvents()
    win = MainWindow(sess)
    try:
        if args.dataset:
            msg = sess.load_dataset(Path(args.dataset))
        elif args.meas:
            msg = sess.load_meas_csv(Path(args.meas), Path(args.truth) if args.truth else None)
        else:
            name = args.scenario or DEFAULT_SCENARIO
            msg = sess.load_scenario(sess.list_scenarios()[name], args.seed)
    except Exception as e:
        print(f"Could not load source: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    try:
        if args.target:
            msg = sess.set_target(**parse_target(args.target))
        for item in args.param:
            sess.set_param(*parse_param(item))
    except Exception as e:
        print(f"Bad --target/--param: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if args.go_at is not None:
        sess._go_at = float(args.go_at)          # Trigger Let's go at this timestamp in Session.advance (including during seek)
    win._loaded(msg)
    win.show()
    if splash is not None:
        splash.finish(win)
    if args.shot:
        return _shot(app, win, sess, args)
    if args.autostart:
        win.start()
    _close_on_sigint(win)
    from .gazebo_launch import GazeboOptions
    kw = dict(show_gazebo=args.gz_window, rviz=args.rviz, sitl_safe_dynamics=not args.no_sitl_safe, vehicle=args.vehicle)
    if args.gz_log_dir:
        kw["log_dir"] = Path(args.gz_log_dir)
    opts = GazeboOptions(**kw)
    win.gz_panel.cb_window.setChecked(opts.show_gazebo)
    win.gz_panel.cb_rviz.setChecked(opts.rviz)
    win.gz_panel.cb_safe.setChecked(opts.sitl_safe_dynamics)
    win.gz_panel.set_vehicle(opts.vehicle)
    win.src_panel.set_target_model(args.gz_target)
    win.gz_panel.log_dir = opts.log_dir
    if args.gz_follow_s is not None:
        win.GZ_RESUME_EXTRA_S = float(args.gz_follow_s)
    if args.go_dist is not None:
        win.ed_go_dist.setText(f"{args.go_dist:g}")
    win.gz_auto(go_after_s=args.gz_go_after, stop_after_s=args.gz_stop_after, quit_on_stop=args.quit_on_stop,
                resume_after_s=args.gz_resume_after)
    if args.gazebo:
        from PySide6.QtCore import QTimer
        win.show_gazebo_tab()
        QTimer.singleShot(300, lambda: win.start_gazebo(opts))
    return app.exec()


def _close_on_sigint(win) -> None:
    """Close the window on SIGINT/SIGTERM so closeEvent shuts down Gazebo/SITL/ROS cleanly."""
    import signal
    from PySide6.QtCore import QTimer
    signal.signal(signal.SIGINT, lambda *_: QTimer.singleShot(0, win.close))
    signal.signal(signal.SIGTERM, lambda *_: QTimer.singleShot(0, win.close))
    t = QTimer(win)                        # Wake Python periodically so signal handlers run while Qt idles
    t.timeout.connect(lambda: None)
    t.start(250)


def _shot(app, win, sess, args) -> int:
    """Synchronously advance to target time, render the scene, and save a window screenshot."""
    win.tick_timer.stop()
    sess.seek(args.shot_t)
    if args.shot_tab == "3d":
        win.view_tabs.setCurrentWidget(win.map3d)
    win._draw(force_ui=True)
    app.processEvents()
    win.map.canvas.draw()
    if args.shot_tab == "3d":
        win.map3d.show_snapshot(win._last_snap, force=True)
        win.map3d.canvas.draw()
    app.processEvents()
    ok = win.grab().save(args.shot)
    print(("saved " + args.shot) if ok else "failed to save image")
    return 0 if ok else 1
