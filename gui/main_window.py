from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from dataclasses import replace
from typing import Optional

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QDoubleValidator, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDockWidget, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSlider, QSplitter, QStackedWidget, QTableView, QTabWidget, QToolBar,
                               QVBoxLayout, QWidget)

from core.ekf import TrackerConfig
from core.behavior import BEHAVIORS
from core.planner_api import auto_cam_tilt_deg, steady_follow_pitch_deg

from . import branding, theme
from .camera_view import CameraView
from .gazebo_launch import VEHICLES, GazeboOptions, build_launch, gazebo_planner_params
from .gazebo_panel import GazeboPanel
from .mission_bar import MissionBar
from .canvas import MapCanvas, View3DCanvas
from .params import gui_tracker_config
from .panels import DisplayPanel, DronePanel, ManualPanel, ParamPanel, SetupPanel, SourcePanel
from .session import Session
from .dashboard import MissionDashboard
from .snapshot import FrameSnapshot, dashboard_values
from .tables import LogTableModel, PlanTableModel, PredictionTableModel

TICK_MS = 33
CAMERA_POLL_MS = 5        # Poll 60.3 Hz Gazebo camera on a dedicated timer instead of waiting for the 33 ms tick
UI_REFRESH_S = 0.25
APPLY_DEBOUNCE_MS = 250
# Scenarios exposed in the Source tab selector; other YAML files remain accessible via CLI and tests.
GUI_SCENARIOS = ("straight_long",
                 # Aerial target scenarios (configs/scenarios_air/)
                 "air_approach_glide", "air_intercept_final", "air_weave_in", "air_flyover_orbit",
                 "air_flyover_uturn", "air_glide_weave_goaround", "air_glide_speed_change")


def _table_view(model, widths=None) -> QTableView:
    """Create a QTableView with fixed column widths to avoid costly ResizeToContents rescans."""
    v = QTableView()
    v.setModel(model)
    v.setAlternatingRowColors(True)
    v.verticalHeader().setDefaultSectionSize(20)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    v.horizontalHeader().setDefaultSectionSize(76)
    for i, wpx in enumerate(widths or []):
        v.setColumnWidth(i, wpx)
    v.setEditTriggers(QTableView.NoEditTriggers)
    return v


class _SelectAllLineEdit(QLineEdit):
    """Line edit that selects all text on focus/click so typing replaces the previous value."""

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        QTimer.singleShot(0, self.selectAll)

    def mousePressEvent(self, e) -> None:
        had = self.hasFocus()
        super().mousePressEvent(e)
        if not had:
            QTimer.singleShot(0, self.selectAll)


class MainWindow(QMainWindow):
    def __init__(self, session: Session) -> None:
        super().__init__()
        theme.apply(QApplication.instance())             # Apply unified palette, font, and stylesheet before creating figures
        self.s = session
        self.setWindowTitle(" — ".join(t for t in (branding.APP_NAME, branding.APP_TAGLINE) if t))
        self.setWindowIcon(branding.app_icon())
        self.resize(1500, 900)
        self.running = False
        self._last_wall = time.perf_counter()
        self._last_ui = 0.0
        self._last_snap: Optional[FrameSnapshot] = None
        self._versions = (-1, -1, -1)
        self.gz_proc = self.gz_link = self.gz_state = None   # Live Gazebo mode state (gui/ros_live.py)
        self._gz_stopping: Optional[threading.Thread] = None
        self._gz_last_panel = 0.0
        self._gz_last_cam_log, self._gz_last_n_images = 0.0, 0
        self._gz_draw_ms: list = []
        self.gz_warnings: list = []
        self._gz_go_after = -1.0          # CLI automation (gz_auto): < 0 triggers Let's go manually
        self._gz_stop_after = 0.0
        self._gz_quit_on_stop = False
        self._gz_ready_t = self._gz_go_t = None
        self._gz_resume_after = -1.0      # Wall-clock auto-resume delay after pausing at follow point; < 0 = manual
        self._gz_reset_hold()

        # --- Center area: map and right-hand camera/tables ---
        self.map = MapCanvas()
        self.map3d = View3DCanvas()
        self.view_tabs = QTabWidget()
        self.view_tabs.addTab(self.map, "2D map")
        self.view_tabs.addTab(self.map3d, "3D view")
        self.pred_model, self.plan_model, self.log_model = PredictionTableModel(), PlanTableModel(), LogTableModel()
        tabs = QTabWidget()
        tabs.addTab(self._with_export(_table_view(self.pred_model, [66, 104, 104, 78, 70, 70, 70, 64, 64, 64, 70, 70, 70]), "Export prediction CSV (120 rows)…", self.export_prediction),
                    "Prediction (120 rows)")
        tabs.addTab(self._with_export(_table_view(self.plan_model, [56, 70, 70, 60, 58, 58, 58, 58, 58, 58, 74, 84, 70]), "Export drone plan CSV…", self.export_plan),
                    "Drone plan")
        tabs.addTab(_table_view(self.log_model, [68, 68, 56, 66, 66, 84, 60, 56]), "Measurement log")
        self.tables_tabs = tabs
        self.camera = CameraView()
        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self.camera)
        self.right_stack.addWidget(tabs)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(2)
        bar = QHBoxLayout()
        self.right_title = QLabel("<b>Drone camera</b>")
        self.btn_tables = QPushButton("Show tables")
        self.btn_tables.setCheckable(True)
        self.btn_tables.setToolTip("Toggle between the drone camera and the tables (prediction 120 rows: time, lat/lon/alt, "
                                   "velocity, σ; drone plan; measurement log)")
        self.btn_tables.toggled.connect(self.show_tables)
        bar.addWidget(self.right_title, 1)
        bar.addWidget(self.btn_tables)
        rv.addLayout(bar)
        rv.addWidget(self.right_stack, 1)
        self.zoom_bar = QWidget()
        self.zoom_bar.setLayout(self._build_zoom())
        rv.addWidget(self.zoom_bar)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view_tabs)
        split.addWidget(right)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 2)                      # Give the map more horizontal space than the side panel
        split.setSizes([1000, 420])
        self.dashboard = MissionDashboard()
        central = QWidget()
        cv = QVBoxLayout(central)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(2)
        self.header = branding.HeaderBar()
        self.header.setVisible(False)                     # Hidden by default to maximize map & camera height (View -> Header)
        self.mission_bar = MissionBar()
        cv.addWidget(self.header)
        cv.addWidget(self.mission_bar)
        cv.addWidget(self.dashboard)
        cv.addWidget(split, 1)
        self.setCentralWidget(central)

        # --- Control dock (Mission | Display | Advanced; auto-hides while running) ---
        self.src_panel = SourcePanel([n for n in GUI_SCENARIOS if n in self.s.list_scenarios()])
        self.param_panel, self.drone_panel = ParamPanel(), DronePanel()
        self.disp_panel, self.manual_panel = DisplayPanel(), ManualPanel()
        self.setup_panel = SetupPanel()
        self.gz_panel = GazeboPanel(target_combo=self.src_panel.cmb_target)

        mission_body = QWidget()
        mv = QVBoxLayout(mission_body)
        mv.setContentsMargins(4, 4, 4, 4)
        mv.setSpacing(6)
        mv.addWidget(self.gz_panel)
        mv.addWidget(self.src_panel.quick_box)
        mv.addWidget(self.setup_panel)
        mv.addWidget(self.drone_panel.quick_box)
        mv.addStretch(1)
        self.mission_tab = QScrollArea()
        self.mission_tab.setWidgetResizable(True)
        self.mission_tab.setWidget(mission_body)
        self.mission_tab.setFrameShape(QScrollArea.NoFrame)

        self.adv_tabs = QTabWidget()
        for w, name in ((self.drone_panel, "Dynamics"), (self.param_panel, "Q · R"),
                        (self.src_panel, "Sources & I/O"), (self.manual_panel, "Manual")):
            self.adv_tabs.addTab(w, name)

        self.ctrl_tabs = QTabWidget()
        for w, name in ((self.mission_tab, "Mission"), (self.disp_panel, "Display"), (self.adv_tabs, "Advanced")):
            self.ctrl_tabs.addTab(w, name)
        dock_body = QWidget()
        dv = QVBoxLayout(dock_body)
        dv.setContentsMargins(2, 2, 2, 2)
        dv.setSpacing(4)
        dv.addWidget(self.ctrl_tabs, 1)
        self.btn_go = QPushButton("Let's go")
        self.btn_go.setIcon(branding.icon("drone", white=True))
        self.btn_go.setIconSize(QSize(20, 20))
        self.btn_go.setToolTip("Freeze the EKF and the 60 s prediction; the drone takes off and follows it at a safe distance")
        self.btn_go.setMinimumHeight(34)
        self.btn_go.setStyleSheet(theme.button_style(theme.ACCENT, "#9db8d9", 13))
        dv.addWidget(self.btn_go)
        # Auto-trigger Let's go when the EKF target estimate enters this horizontal radius around Base (empty = manual)
        row = QHBoxLayout()
        row.addWidget(QLabel("Auto Let's go ≤"))
        self.ed_go_dist = _SelectAllLineEdit()
        self.ed_go_dist.setPlaceholderText("off")
        self.ed_go_dist.setValidator(QDoubleValidator(0.0, 1.0e6, 1))
        self.ed_go_dist.setMaximumWidth(70)
        self.ed_go_dist.setToolTip("Horizontal distance from the target (EKF estimate) to Base. The drone departs automatically when "
                                   "the target comes within it (or right away if it already is, once the EKF tracks the target).\n"
                                   "Empty = the drone departs only when you press “Let's go”.")
        row.addWidget(self.ed_go_dist)
        row.addWidget(QLabel("m of Base"))
        row.addStretch(1)
        dv.addLayout(row)
        self._auto_go_done = False
        # Follow-point breakpoint controls: post-approach behavior and auto-pause toggle
        row = QHBoxLayout()
        row.addWidget(QLabel("After approach:"))
        self.cb_behavior = QComboBox()
        for key, text in BEHAVIORS.items():
            self.cb_behavior.addItem(text, key)
        self.cb_behavior.setToolTip("What the drone does after the breakpoint (it reached the follow point: turned around, at the\n"
                                    "follow offset, velocity matched). 1 = follow and film (current). 2 = LAST_PHASE: tail chase —\n"
                                    "ram the target with image PNG guidance (last_phase_guidance/), NO minimum distance.\n"
                                    "Internal GUI: ideal bbox from the TRUE target (drone-sized, no noise). Ends -> brake + hover.\n"
                                    "The choice is applied when the behaviour starts (Resume, or at the breakpoint without auto-pause).")
        row.addWidget(self.cb_behavior, 1)
        dv.addLayout(row)
        opt_row = QHBoxLayout()
        self.chk_autopause = QCheckBox("Auto-pause")
        self.chk_autopause.setToolTip("Pause the simulation (and Gazebo) at the breakpoint; “Resume” then starts the behaviour above.\n"
                                      "Off: no pause, the behaviour starts at the breakpoint. Pause / Resume work as usual.")
        self.chk_autohide = QCheckBox("Auto-hide settings")
        self.chk_autohide.setChecked(True)
        self.chk_autohide.setToolTip("Automatically collapse this Settings panel when simulation/Gazebo starts to maximize map & camera.\n"
                                     "Click ‘Settings’ (F2) on the toolbar to reopen at any time.")
        opt_row.addWidget(self.chk_autopause)
        opt_row.addWidget(self.chk_autohide)
        opt_row.addStretch(1)
        dv.addLayout(opt_row)
        self.btn_resume = QPushButton("Resume following")
        self.btn_resume.setIcon(branding.icon("resume", white=True))
        self.btn_resume.setIconSize(QSize(20, 20))
        self.btn_resume.setToolTip("The simulation stopped when the drone reached the follow point; keep following the predicted target")
        self.btn_resume.setMinimumHeight(32)
        self.btn_resume.setStyleSheet(theme.button_style(theme.SUCCESS, "#a8d5b9", 13))
        self.btn_resume.setEnabled(False)
        self.btn_resume.setVisible(False)
        dv.addWidget(self.btn_resume)
        dock = QDockWidget("Settings", self)
        dock.setWidget(dock_body)
        dock.setMinimumWidth(320)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.dock = dock
        self._dock_auto_hidden = False

        self._build_transport()
        self._build_menu()
        self._build_status()
        self._connect()

        self.tick_timer = QTimer(self)
        self.tick_timer.setTimerType(Qt.PreciseTimer)
        self.tick_timer.timeout.connect(self._tick)
        self.tick_timer.start(TICK_MS)
        self.cam_timer = QTimer(self)                     # Push new Gazebo camera frames to CameraView
        self.cam_timer.setTimerType(Qt.PreciseTimer)
        self.cam_timer.timeout.connect(self._cam_tick)
        self.cam_timer.start(CAMERA_POLL_MS)
        self.apply_timer = QTimer(self)
        self.apply_timer.setSingleShot(True)
        self.apply_timer.timeout.connect(self._apply_pending)
        self._refresh_all_panels()
        from .ros_live import ros_available
        self._ros_missing = ros_available()
        if self._ros_missing:
            self.gz_panel.set_unavailable(self._ros_missing)

    # --- UI setup ---
    def show_tables(self, on: bool) -> None:
        self.right_stack.setCurrentIndex(1 if on else 0)
        self.right_title.setText("<b>Tables</b>" if on else "<b>Drone camera</b>")
        self.btn_tables.setText("Show camera" if on else "Show tables")
        self._sync_zoom_visibility()
        if on and self._last_snap is not None:
            self._versions = (-1, -1, -1)
            self._refresh_ui(self._last_snap)

    def show_gazebo_tab(self) -> None:
        """Select the Mission tab (which contains Gazebo launch controls)."""
        self.ctrl_tabs.setCurrentWidget(self.mission_tab)

    def _sync_zoom_visibility(self) -> None:
        """Show the camera Zoom bar only when camera is visible and Follow-and-film mode is selected."""
        show = (not self.btn_tables.isChecked()) and (self.s.settings.after_approach != "last_phase")
        self.zoom_bar.setVisible(show)

    def _toggle_settings_dock(self, checked: bool) -> None:
        self._dock_auto_hidden = False
        self.dock.setVisible(checked)

    def _auto_hide_settings_if_enabled(self) -> None:
        if self.chk_autohide.isChecked() and self.dock.isVisible():
            self._dock_auto_hidden = True
            self.dock.hide()

    def _restore_auto_hidden_settings(self) -> None:
        if self._dock_auto_hidden:
            self._dock_auto_hidden = False
            self.dock.show()

    def _with_export(self, view: QTableView, text: str, slot) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(view, 1)
        b = QPushButton(text)
        b.clicked.connect(slot)
        lay.addWidget(b)
        return w

    def _build_transport(self) -> None:
        tb = QToolBar("Transport")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(18, 18))
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.act_settings = QAction(branding.icon("settings"), "Settings", self)
        self.act_settings.setCheckable(True)
        self.act_settings.setChecked(True)
        self.act_settings.setShortcut(QKeySequence("F2"))
        self.act_settings.setToolTip("Show or hide the Settings side panel (F2)")
        self.act_settings.triggered.connect(self._toggle_settings_dock)
        self.dock.visibilityChanged.connect(self.act_settings.setChecked)
        tb.addAction(self.act_settings)
        tb.addSeparator()

        self.act_start = QAction(branding.icon("play"), "Start", self)
        self.act_start.setShortcut(QKeySequence("Space"))
        self.act_pause = QAction(branding.icon("pause"), "Pause", self)
        self.act_reset = QAction(branding.icon("reset"), "Reset", self)
        self.act_start.triggered.connect(self.start)
        self.act_pause.triggered.connect(self.pause)
        self.act_reset.triggered.connect(self.reset)
        for a in (self.act_start, self.act_pause, self.act_reset):
            tb.addAction(a)
        tb.addSeparator()
        self.act_go = QAction(branding.icon("drone", white=True), "Let's go", self)
        self.act_go.setToolTip("Freeze the EKF and the 60 s prediction; the drone takes off and follows it at a safe distance")
        self.act_go.triggered.connect(self.lets_go)
        tb.addAction(self.act_go)
        w = tb.widgetForAction(self.act_go)
        if w is not None:
            w.setStyleSheet(f"QToolButton{{font-weight:700; color:white; background:{theme.ACCENT}; border-radius:4px; padding:3px 10px}}"
                            "QToolButton:disabled{background:#9db8d9}")
        self.act_resume = QAction(branding.icon("resume"), "Resume following", self)
        self.act_resume.setToolTip("Keep following after the stop at the follow point")
        self.act_resume.setEnabled(False)
        self.act_resume.triggered.connect(self.resume_following)
        tb.addAction(self.act_resume)
        self.act_stop_gz = QAction(branding.icon("stop", white=True), "Stop Gazebo", self)
        self.act_stop_gz.setToolTip("Stop the running Gazebo + SITL + ROS 2 simulation")
        self.act_stop_gz.setVisible(False)
        self.act_stop_gz.triggered.connect(self.stop_gazebo)
        tb.addAction(self.act_stop_gz)
        w_stop = tb.widgetForAction(self.act_stop_gz)
        if w_stop is not None:
            w_stop.setStyleSheet(f"QToolButton{{font-weight:700; color:white; background:{theme.DANGER}; border-radius:4px; padding:3px 10px}}"
                                 "QToolButton:disabled{background:#e8a9a9}")
        self._sim_only_actions = [self.act_reset]

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("Load measurement CSV…", self.open_meas, None), ("Load truth CSV…", self.open_truth, None),
                                ("Load dataset (_meta.json)…", self.open_dataset, None),
                                ("Export prediction CSV…", self.export_prediction, QKeySequence("Ctrl+E")),
                                ("Export plan CSV…", self.export_plan, None), ("Save current view as PNG…", self.save_png, None),
                                ("Quit", self.close, QKeySequence("Ctrl+Q"))):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)
        v = self.menuBar().addMenu("&View")
        v.addAction(self.dock.toggleViewAction())
        self.act_header = QAction("Header (logos)", self)
        self.act_header.setCheckable(True)
        self.act_header.setChecked(False)
        self.act_header.toggled.connect(self.header.setVisible)
        v.addAction(self.act_header)
        h = self.menuBar().addMenu("&Help")
        self.act_about = QAction(branding.icon("info"), f"About {branding.APP_NAME}…", self)
        self.act_about.triggered.connect(self.show_about)
        h.addAction(self.act_about)

    def about_dialog(self) -> "branding.AboutDialog":
        st = getattr(self.s.planner, "solver_status", None)
        return branding.AboutDialog(self, st() if st else type(self.s.planner).__name__)

    def show_about(self) -> None:
        self.about_dialog().exec()

    def flash(self, msg: str, ms: int = 5000) -> None:
        self.st_msg.setText(msg)
        self._msg_timer.start(ms)

    def _build_status(self) -> None:
        sb = self.statusBar()
        self.st_left, self.st_msg, self.st_mid, self.st_right = QLabel(), QLabel(), QLabel(), QLabel()
        sb.addWidget(self.st_left, 3)
        sb.addWidget(self.st_msg, 3)
        sb.addPermanentWidget(self.st_mid)
        sb.addPermanentWidget(self.st_right)
        self._msg_timer = QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(lambda: self.st_msg.setText(""))

    def _connect(self) -> None:
        sp = self.src_panel
        sp.scenarioRequested.connect(self.load_scenario)
        sp.openMeas.connect(self.open_meas)
        sp.openTruth.connect(self.open_truth)
        sp.openDataset.connect(self.open_dataset)
        sp.manualRequested.connect(self.use_manual)
        sp.udpRequested.connect(self.use_udp)
        sp.pickLinkYaml.connect(self.pick_link_yaml)
        self.param_panel.paramChanged.connect(self._param)
        self.param_panel.resetRequested.connect(self.reload_tracker_yaml)
        self.drone_panel.paramChanged.connect(self._param)
        self.drone_panel.presetRequested.connect(self.apply_preset)
        self.drone_panel.autoCamChanged.connect(lambda on: self._param("auto_cam_tilt", bool(on)))
        self.drone_panel.gimbalChanged.connect(lambda on: self._param("planner.cam_gimbal", bool(on)))
        self.drone_panel.approachChanged.connect(lambda on: self._param("planner.approach_from_behind", bool(on)))
        self.cb_behavior.currentIndexChanged.connect(lambda _i: self._param("after_approach", self.cb_behavior.currentData()))
        self.chk_autopause.toggled.connect(lambda on: self._param("stop_at_arrival", bool(on)))
        su = self.setup_panel
        su.originApply.connect(self.apply_origin)
        su.originSave.connect(self.save_origin)
        su.targetApply.connect(self.apply_target)
        self.btn_go.clicked.connect(self.lets_go)
        self.btn_resume.clicked.connect(self.resume_following)
        self.disp_panel.optionsChanged.connect(self._display_options)
        self.disp_panel.optionsChanged.connect(self.map.set_options)
        self.disp_panel.optionsChanged.connect(self.map3d.set_options)
        self.view_tabs.currentChanged.connect(lambda _i: self._push_3d(force=True))
        self.disp_panel.viewModeRequested.connect(self.map.set_view_mode)
        self.map.viewModeChanged.connect(self.disp_panel.set_view_mode)
        self.gz_panel.startRequested.connect(self.start_gazebo)
        self.gz_panel.stopRequested.connect(self.stop_gazebo)
        mp = self.manual_panel
        mp.submitRequested.connect(self.submit_manual)
        mp.fillRequested.connect(self.fill_manual)
        mp.clearRequested.connect(lambda: self.use_manual(ask=False))

    # --- Playback control ---
    @property
    def gz_mode(self) -> bool:
        return self.gz_state is not None

    def start(self) -> None:
        if self.gz_mode:                                  # In Gazebo mode, Start resumes from user pause or finished hold
            if self._gz_hold in ("user", "finished"):
                self.resume_following()
            return
        if self.s.finished:
            self.reset()
        self.running = True
        self._last_wall = time.perf_counter()
        self._auto_hide_settings_if_enabled()

    def pause(self) -> None:
        if self.gz_mode:                                  # Pausing Gazebo halts lockstep SITL and /clock ROS nodes together
            if self._gz_hold is None:
                self._gz_hold = "user"
                self._gz_world_pause(True)
                self.flash("Gazebo paused — press Resume (or Start) to continue", 8000)
                print("[gui] pause (user)", flush=True)
            return
        self.running = False

    def lets_go(self) -> None:
        if self.gz_mode:
            if self._gz_go_t is None:                     # Reference timestamp for --gz-stop-after
                self._gz_go_t = time.perf_counter()
            msg = self._guard(self.gz_link.go)
            if msg:
                self.flash(f"Gazebo: {msg}", 8000)
            return
        msg = self._guard(self.s.lets_go)
        if msg:
            self.flash(msg, 8000)
            if not self.running and not self.s.finished:
                self.start()
            self._draw(force_ui=True)

    def resume_following(self) -> None:
        """Resume after arrival pause, user pause, or exceeding GZ_RESUME_EXTRA_S in Gazebo."""
        if self.gz_mode:
            if self._gz_hold == "arrival":
                self._gz_hold, self._gz_released = None, True
                self._gz_resume_sim_t = self.gz_state.t_now
                self._gz_begin_behavior()
                self._gz_world_pause(False)
                lim = self.GZ_RESUME_EXTRA_S
                self.flash(f"Resumed: following for {lim:.0f} s more, then the simulation stops" if lim > 0
                           else "Resumed: following the predicted target (no automatic stop; Pause / Stop by hand)", 8000)
                print("[gui] resume following", flush=True)
            elif self._gz_hold in ("user", "finished"):
                if self._gz_hold == "finished":           # Resume past finished hold without auto-pausing again
                    self._gz_resume_sim_t = math.inf
                self._gz_hold = None
                self._gz_world_pause(False)
                self.flash("Gazebo resumed", 5000)
                print("[gui] resume (user)", flush=True)
            return
        if not self.s.arrived:                            # In internal simulation, Resume after Pause acts like Start
            if not self.running and not self.s.finished:
                self.start()
                self._draw(force_ui=True)
            return
        msg = self._guard(self.s.resume_after_arrival)
        if msg:
            self.flash(msg, 6000)
            if not self.s.finished:
                self.start()
            self._draw(force_ui=True)

    def reset(self) -> None:
        if self.gz_mode:
            return
        self.running = False
        self._auto_go_done = False
        self.s.reset()
        self.map.renderer.reset_view()
        self.map3d.renderer.reset_view()
        self.disp_panel.set_view_mode("fit")
        self._draw(force_ui=True)

    # ================================================================== tick
    def _tick(self) -> None:
        if self.gz_mode or self._gz_stopping is not None:
            self._gz_tick()
            return
        now = time.perf_counter()
        wall_dt = min(now - self._last_wall, 0.1)
        self._last_wall = now
        if self.running:
            self.s.advance(wall_dt)
            if self.s.finished:
                self.running = False
            self._draw()
            self._auto_go_step(self._last_snap)
        elif self._last_snap is None:
            self._draw(force_ui=True)

    def _draw(self, force_ui: bool = False) -> None:
        if self.gz_mode:
            snap = self.gz_state.snapshot()
            snap.arrived = self._gz_hold == "arrival"
            snap.finished = self._gz_hold == "finished"
        else:
            snap = self.s.snapshot()
        self._last_snap = snap
        self.dashboard.update_values(dashboard_values(snap))
        self.mission_bar.update_from(snap)
        self.map.show_snapshot(snap)
        self._push_3d()
        now = time.perf_counter()
        if force_ui or now - self._last_ui >= UI_REFRESH_S:
            self._last_ui = now
            self._refresh_ui(snap)

    def _push_3d(self, force: bool = False) -> None:
        """Render the 3D view only while its tab is active (throttled to ~12 Hz)."""
        if self.view_tabs.currentWidget() is self.map3d and self._last_snap is not None:
            self.map3d.show_snapshot(self._last_snap, force=force)

    def _refresh_ui(self, s: FrameSnapshot) -> None:
        v = (s.pred_version, s.plan_version, s.log_version)
        if v[0] != self._versions[0]:
            self.pred_model.set_table(s.table)
        if v[1] != self._versions[1]:
            self.plan_model.set_plan(s.plan)
        if v[2] != self._versions[2]:
            self.log_model.set_events(s.recent_events)
        self._versions = v
        st = s.stats
        o = self.s.frame.origin
        gz_run = {"arrival": "GAZEBO (paused at the follow point)", "finished": "GAZEBO (finished, paused)",
                  "user": "GAZEBO (paused)"}.get(
            getattr(self, "_gz_hold", None), "GAZEBO (live)")
        run = gz_run if self.gz_mode else ('RUNNING' if self.running else
                                                    ('ARRIVED' if s.arrived else ('FINISHED' if s.finished else 'paused')))
        self.st_left.setText(f"{s.source_name} | meas: {int(st['n_meas'])}  gated: {int(st['n_gated'])}  OOSM: {int(st['n_oosm'])}  "
                             f"| {run}")
        self.st_mid.setText(f"Origin {o.lat_deg:.5f}°, {o.lon_deg:.5f}°, {o.alt_m:.0f} m {o.alt_datum}")
        can_go = s.phase == "tracking" and s.tracking
        label = {"tracking": "Let's go", "go": "Flying…", "hover": "Hovering"}.get(s.phase, "Let's go")
        self.act_go.setEnabled(can_go)
        self.act_go.setText(label)
        self.btn_go.setEnabled(can_go)
        self.btn_go.setText(label)
        if self.gz_mode:                                  # Allow Resume whenever Gazebo is held for any reason
            paused = getattr(self, "_gz_hold", None) is not None
        else:
            paused = s.arrived or (not self.running and not s.finished and s.t_now_s > s.t0_s + 1e-9)
        at_bp = s.arrived or (self.gz_mode and getattr(self, "_gz_hold", None) == "arrival")
        nxt = "LAST_PHASE" if self.s.settings.after_approach == "last_phase" else "following"
        rlabel = f"Resume → {nxt}" if at_bp else "Resume"
        for wdg in (self.act_resume, self.btn_resume):
            wdg.setEnabled(paused)
            wdg.setText(rlabel)
        self.btn_resume.setVisible(paused)
        self.param_panel.set_modes(s.active_model, s.model_probs, frozen=s.phase != "tracking")
        self._update_solver_label()
        self.st_right.setText(f"2D {self.map.renderer.last_draw_ms:.1f} ms · 3D {self.map3d.renderer.last_draw_ms:.1f} ms/frame")

    # --- Parameters ---
    def _param(self, path: str, value) -> None:
        try:
            self.s.set_param(path, value)
        except Exception as e:                              # Rejected by dataclass validation
            QMessageBox.warning(self, "Invalid parameter", f"{path} = {value}\n{e}")
            self._refresh_all_panels()
            return
        if path == "after_approach":
            self._sync_zoom_visibility()
        if path == "cam_focal_ff_mm":                     # Refresh read-only FOV fields
            self.drone_panel.load(self.s.get_param)
        if path.startswith("planner.") or path in ("auto_cam_tilt", "cam_focal_ff_mm"):
            self._sync_auto_cam()
        self.apply_timer.start(APPLY_DEBOUNCE_MS)

    def _sync_auto_cam(self) -> None:
        """Sync camera pitch widgets and helper text after target speed or drone parameter changes."""
        st = self.s.settings
        for spec, sb in self.drone_panel._rows:
            if spec.path == "planner.cam_tilt_deg":
                sb.blockSignals(True)
                sb.setValue(spec.scale * st.planner.cam_tilt_deg)
                sb.blockSignals(False)
        self.drone_panel.set_gimbal(st.planner.cam_gimbal)
        self.drone_panel.set_approach(st.planner.approach_from_behind)
        v = st.target.v_max_mps
        ref = "horizon (gimbal)" if st.planner.cam_gimbal else "body x axis (fixed camera)"
        if not st.auto_cam_tilt:
            self.drone_panel.set_auto_cam(False, f"manual pitch vs. {ref} (tick ‘auto’ to compute it from the target speed)")
            return
        th = steady_follow_pitch_deg(v, st.planner)
        if st.planner.cam_gimbal:
            self.drone_panel.set_auto_cam(True, f"gimbal: camera {-st.planner.cam_tilt_deg:+.1f}° vs. horizon = line of sight "
                                                f"to the target (follow offset); drone nose-down θ ≈ {th:.1f}° at {v:g} m/s "
                                                "is cancelled by the gimbal")
            return
        gz = []
        for veh in VEHICLES:
            try:
                p = gazebo_planner_params(st.planner, True, veh, self.s.target_start_enu()[2])
                gz.append(f"{veh} {-auto_cam_tilt_deg(v, p):+.1f}°")
            except Exception:                                    # noqa: BLE001 — informational status only
                pass
        self.drone_panel.set_auto_cam(True, f"target {v:g} m/s: drone nose-down θ ≈ {th:.1f}° -> camera "
                                            f"{-st.planner.cam_tilt_deg:+.1f}°. Gazebo (at Start): " + ", ".join(gz))

    def _apply_pending(self) -> None:
        if self.s.apply_pending():
            self._draw(force_ui=True)

    def reload_tracker_yaml(self) -> None:
        self.s.set_tracker_config(gui_tracker_config(self.s.root))
        self._refresh_all_panels()
        self.apply_timer.start(APPLY_DEBOUNCE_MS)

    def _sync_breakpoint_controls(self) -> None:
        st = self.s.settings
        self.cb_behavior.blockSignals(True)
        self.cb_behavior.setCurrentIndex(max(self.cb_behavior.findData(st.after_approach), 0))
        self.cb_behavior.blockSignals(False)
        self.chk_autopause.blockSignals(True)
        self.chk_autopause.setChecked(bool(st.stop_at_arrival))
        self.chk_autopause.blockSignals(False)
        self._sync_zoom_visibility()

    def _refresh_all_panels(self) -> None:
        self._sync_breakpoint_controls()
        self.param_panel.load(self.s.get_param)
        self.drone_panel.load(self.s.get_param)
        self._sync_auto_cam()
        self._update_solver_label()
        self.setup_panel.load(self.s.frame, self.s.settings.target)
        if self.s._scenario is not None:
            self.src_panel.set_scenario(self.s._scenario[0].stem, self.s._scenario[1])
        self.map.set_geo_from_frame(self.s.frame)
        self.map3d.set_geo_from_frame(self.s.frame)
        self.disp_panel.set_truth_available(self.s.truth is not None)
        self.src_panel.set_source_name(self.s.source.name if self.s.source else "—")
        self._draw(force_ui=True)

    # --- Source loading ---
    def _loaded(self, msg: str) -> None:
        self.running = False
        self._auto_go_done = False
        self.map.renderer.reset_view()
        self.map3d.renderer.reset_view()
        self.disp_panel.set_view_mode("fit")
        self._refresh_all_panels()
        self.src_panel.set_source_name(self.s.source.name, msg)
        self.flash(msg, 8000)

    def _guard(self, fn, *a):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return fn(*a)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Error", f"{type(e).__name__}: {e}")
            return None
        finally:
            while QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()

    # --- Origin, target, and drone setup ---
    def apply_origin(self, lat: float, lon: float, alt: float) -> None:
        msg = self._guard(self.s.set_origin, lat, lon, alt)
        if msg:
            self._loaded(msg)

    def save_origin(self) -> None:
        p = self._guard(self.s.save_origin)
        if p:
            self.flash(f"Origin saved to {p}")

    def apply_target(self, kw: dict) -> None:
        msg = self._guard(lambda: self.s.set_target(**kw))
        if msg:
            self._sync_auto_cam()
            self._loaded(msg)
            self.apply_timer.start(APPLY_DEBOUNCE_MS)

    def _update_solver_label(self) -> None:
        st = getattr(self.s.planner, "solver_status", None)
        self.drone_panel.set_solver(st() if st else type(self.s.planner).__name__)

    def apply_preset(self, name: str) -> None:
        if self._guard(lambda: self.s.apply_planner_preset(name) or True):
            self._refresh_all_panels()
            self.apply_timer.start(APPLY_DEBOUNCE_MS)
            self.flash(f"Drone preset ‘{name}’ applied")

    def _display_options(self, o) -> None:
        """Match the drawn drone plan horizon to the prediction uncertainty horizon."""
        self.s.display_horizon_s = float(o.unc_horizon_s)
        self._draw(force_ui=True)

    def load_scenario(self, name: str, seed: int) -> None:
        msg = self._guard(self.s.load_scenario, self.s.list_scenarios()[name], seed)
        if msg:
            self._loaded(msg)

    def pick_link_yaml(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Link configuration", str(self.s.root / "configs"), "YAML (*.yaml *.yml)")
        if p:
            self.s.link_cfg_path = Path(p)
            self.flash(f"Link config: {p} (applied on the next ‘Generate & load scenario’)", 6000)

    def open_meas(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "BS measurement CSV", str(self.s.root / "data"), "CSV (*.csv)")
        if not p:
            return
        msg = self._guard(self.s.load_meas_csv, Path(p))
        if msg:
            far = self.s.check_origin()
            if far > 20_000 and self.s.truth is None:
                r = QMessageBox.question(self, "Origin far from data",
                                         f"The measurements are {far / 1000:.1f} km from the Origin (configs/origin.json).\n"
                                         "Set Origin = first measurement? (There must be a single Origin for the code, Gazebo and SITL.)")
                if r == QMessageBox.Yes:
                    self.s.recenter_origin_on_first_measurement()
                    msg += " | Origin ← first measurement"
            elif far > 20_000:
                QMessageBox.warning(self, "Origin far from data", f"The measurements are {far / 1000:.1f} km from the Origin — check Origin/datum.")
            self._loaded(msg)

    def open_truth(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Ground-truth CSV", str(self.s.root / "data"), "CSV (*.csv)")
        if p:
            msg = self._guard(self.s.load_truth_csv_only, Path(p))
            if msg:
                self._loaded(msg)

    def open_dataset(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Dataset", str(self.s.root / "data"), "Metadata (*_meta.json)")
        if p:
            msg = self._guard(self.s.load_dataset, Path(p))
            if msg:
                self._loaded(msg)

    def use_manual(self, ask: bool = True) -> None:
        if ask and self.s.source is not None and not self.s.is_manual:
            if QMessageBox.question(self, "Manual", "Switch to the manual source? The current session will be reset.") != QMessageBox.Yes:
                return
        self.s.use_manual(self.manual_panel.clock.currentText())
        self._loaded("Manual source: add measurements in Advanced → Manual (the clock runs when you press Start)")
        self.ctrl_tabs.setCurrentWidget(self.adv_tabs)
        self.adv_tabs.setCurrentWidget(self.manual_panel)
        self.dock.show()

    def use_udp(self, host: str, port: int) -> None:
        msg = self._guard(self.s.use_udp, host, port, self.manual_panel.clock.currentText())
        if msg:
            self._loaded(msg)
            self.start()

    # --- Manual measurements ---
    def submit_manual(self) -> None:
        if not self.s.is_manual:
            self.use_manual()
            if not self.s.is_manual:
                return
        try:
            m = self.manual_panel.build_measurement(self.s.frame)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid measurement", str(e))
            return
        self.s.push_manual(m)
        self.manual_panel.advance_time()
        self._draw(force_ui=True)

    def fill_manual(self) -> None:
        est = self.s.estimate()
        if est is None:
            self.flash("No estimate yet (need at least one measurement with velocity, or two positions)", 4000)
            return
        self.manual_panel.fill_enu(self.s.t_now, *est.p_enu, *est.v_enu)

    # --- Export ---
    def export_prediction(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export prediction", "pred.csv", "CSV (*.csv)")
        if p:
            try:
                self.s.export_prediction(Path(p))
                self.flash(f"Wrote {p}", 5000)
            except Exception as e:
                QMessageBox.warning(self, "Export failed", str(e))

    def export_plan(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export plan", "plan.csv", "CSV (*.csv)")
        if p:
            try:
                self.s.export_plan(Path(p))
                self.flash(f"Wrote {p}", 5000)
            except Exception as e:
                QMessageBox.warning(self, "Export failed", str(e))

    def save_png(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save image", "map.png", "PNG (*.png)")
        if p:
            (self.map3d if self.view_tabs.currentWidget() is self.map3d else self.map).save_png(p)

    # ================================================================== Gazebo + SITL (ROS 2)
    def start_gazebo(self, opts: GazeboOptions) -> None:
        if self.gz_mode or self._gz_stopping is not None:
            return
        if self._ros_missing:
            QMessageBox.warning(self, "Gazebo", "ROS 2 is not available — start the GUI with scripts/run_gui.sh")
            return
        if self.s._scenario is None:
            QMessageBox.warning(self, "Gazebo", "Load a simulated scenario first (Source tab -> Generate & load scenario).")
            return
        import subprocess
        if subprocess.run(["pgrep", "-f", "build/sitl/bin/[a]rducopter"], capture_output=True).returncode == 0:
            QMessageBox.warning(self, "Gazebo", "Another ArduPilot SITL is already running (ports 5760/14550 busy). Stop it first.")
            return
        if not self._apply_pending_setup():
            return
        path, seed = self.s._scenario
        opts = replace(opts, target=self.src_panel.target_model())      # Target model selected in SourcePanel
        plan = self._guard(build_launch, self.s.root, self.s.settings, self.s.frame, path, int(seed or 0),
                           self.s.link_cfg_path, self.s.target_start_enu(), opts)
        if plan is None:
            return
        from .ros_live import LiveState, RosLink, StackProcess
        self.running = False
        try:
            self.gz_proc = StackProcess(plan.argv, plan.env, self.s.root)
            state = LiveState(self.s.frame, plan.planner, path.stem)
            self.gz_link = RosLink(state)
        except Exception as e:                                # noqa: BLE001
            if self.gz_proc is not None:
                self.gz_proc.stop()
            self.gz_proc = self.gz_link = None
            QMessageBox.critical(self, "Gazebo", f"{type(e).__name__}: {e}")
            return
        self.gz_state = state
        self._gz_last_cam_log, self._gz_last_n_images = 0.0, 0
        self._zoom_reset(True)
        self._send_zoom()                  # Send initial Zoom target fraction for Follow-and-film mode
        self._gz_plan = plan
        self._auto_go_done = False
        self._gz_ready_t = self._gz_go_t = None
        self._gz_reset_hold()
        self._set_gz_locked(True)
        self._auto_hide_settings_if_enabled()
        self.btn_tables.setChecked(False)
        self.camera.clear("Waiting for the Gazebo camera…\n(Gazebo + SITL start in ~20 s; the drone takes off, then the target "
                          "starts and the EKF initialises; press “Let's go” when ready)")
        self.map.renderer.reset_view()
        self.map3d.renderer.reset_view()
        self.disp_panel.set_view_mode("fit")
        msg = f"Gazebo started: {path.stem} (seed {seed}), log {plan.log_dir}"
        if plan.warnings:                                  # Avoid modal dialog that would block the GUI event loop during startup
            msg += " | WARNING: " + "; ".join(plan.warnings)
        self.gz_warnings = list(plan.warnings)
        if plan.notes:
            msg += " | " + "; ".join(plan.notes)
        self.flash(msg, 15000)

    # Extra simulation seconds to follow after Resume before auto-pausing Gazebo (0 = never auto-stop; CLI: --gz-follow-s)
    GZ_RESUME_EXTRA_S = 0.0

    def _gz_reset_hold(self) -> None:
        self._gz_hold = None              # None | "arrival" (waiting for Resume) | "user" (paused) | "finished" (extra time elapsed)
        self._gz_released = False
        self._gz_resume_sim_t = math.nan
        self._gz_hold_wall = math.nan
        self._gz_pause_thread: Optional[threading.Thread] = None

    def _gz_world_pause(self, pause: bool) -> None:
        """Invoke Gazebo WorldControl pause/unpause for world 'chase' in a background thread."""
        import os
        import subprocess
        env = dict(os.environ, GZ_PARTITION=os.environ.get("DRONE_CHASE_GZ_PARTITION", "drone_chase"))
        cmd = ["gz", "service", "-s", "/world/chase/control", "--reqtype", "gz.msgs.WorldControl", "--reptype",
               "gz.msgs.Boolean", "--timeout", "3000", "--req", f"pause: {'true' if pause else 'false'}"]

        def work():
            for _ in range(3):
                try:
                    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
                    if "true" in r.stdout:
                        print(f"[gui] Gazebo {'paused' if pause else 'resumed'}", flush=True)
                        return
                except (OSError, subprocess.TimeoutExpired):
                    pass
            print(f"[gui] Gazebo {'pause' if pause else 'resume'} FAILED", flush=True)
        self._gz_pause_thread = threading.Thread(target=work, daemon=True)
        self._gz_pause_thread.start()

    def _gz_begin_behavior(self) -> str:
        """Notify chase_node to start the selected post-approach behavior on /chase/behavior."""
        name = self.s.settings.after_approach
        if self.gz_link is not None:
            try:
                self.gz_link.begin_behavior(name)
            except Exception as e:                       # noqa: BLE001 — do not crash GUI on ROS errors
                self.flash(f"Gazebo: cannot send the behaviour: {e}", 8000)
        print(f"[gui] behaviour after approach: {name}", flush=True)
        return BEHAVIORS.get(name, name)

    def _gz_hold_step(self, now: float) -> None:
        st = self.gz_state
        if st is None:
            return
        if self._gz_hold is None and not self._gz_released and st.status.get("phase") == "go" \
                and math.isfinite(st.t_arr_pred) and not self.s.settings.stop_at_arrival:     # Breakpoint without auto-pause
            self._gz_released = True
            name = self._gz_begin_behavior()
            self.flash(f"ARRIVED at the follow point {st.t_arr_pred:.1f} s after Let's go (no auto-pause) -> {name}", 10000)
            print(f"[gui] arrived t+{st.t_arr_pred:.1f} s -> no pause, behaviour {name}", flush=True)
        elif self._gz_hold is None and not self._gz_released and st.status.get("phase") == "go" \
                and math.isfinite(st.t_arr_pred):
            self._gz_hold, self._gz_hold_wall = "arrival", now
            self._gz_world_pause(True)
            off = getattr(st, "arr_steady_offset_m", math.nan)
            how = "" if not math.isfinite(off) else f" (steady, {off:.1f} m from the ideal point: blocked by a constraint)"
            self.flash(f"ARRIVED at the follow point{how} {st.t_arr_pred:.1f} s after Let's go -> Gazebo paused. "
                       + (f"“Resume following” runs {self.GZ_RESUME_EXTRA_S:.0f} s more." if self.GZ_RESUME_EXTRA_S > 0
                          else "“Resume following” keeps following (no automatic stop)."), 15000)
            print(f"[gui] arrived t+{st.t_arr_pred:.1f} s{how} -> pause", flush=True)
        elif self._gz_hold == "arrival" and self._gz_resume_after >= 0 and now - self._gz_hold_wall >= self._gz_resume_after:
            self.resume_following()
        elif self._gz_hold is None and self._gz_released and self.GZ_RESUME_EXTRA_S > 0 \
                and st.t_now >= self._gz_resume_sim_t + self.GZ_RESUME_EXTRA_S:
            self._gz_hold = "finished"
            self._gz_world_pause(True)
            self.flash(f"{self.GZ_RESUME_EXTRA_S:.0f} s after Resume -> simulation finished (Gazebo paused). Stop to end.", 15000)
            print(f"[gui] finished: {self.GZ_RESUME_EXTRA_S:.0f} s after Resume", flush=True)

    # --- Auto Let's go by target distance to Base ---
    def auto_go_dist(self) -> Optional[float]:
        t = self.ed_go_dist.text().strip().replace(",", ".")
        try:
            v = float(t)
        except ValueError:
            return None
        return v if v >= 0 and math.isfinite(v) else None

    def _auto_go_step(self, snap) -> None:
        """Evaluate auto Let's go distance threshold once per run (re-armed on reset or rewind)."""
        if snap is None:
            return
        if self._auto_go_done:                 # Re-arm once the mission returns to tracking after having launched
            if snap.phase in ("go", "hover"):
                self._auto_go_went = True
            elif getattr(self, "_auto_go_went", False):
                self._auto_go_done = self._auto_go_went = False
        d_go = self.auto_go_dist()
        if d_go is None or self._auto_go_done or snap.est_pos is None:
            return
        if not (snap.phase == "tracking" and snap.tracking):
            return
        base = snap.base_enu if snap.base_enu is not None else np.zeros(3)
        d = float(np.hypot(*(np.asarray(snap.est_pos, float)[:2] - np.asarray(base, float)[:2])))
        if math.isfinite(d) and d <= d_go:
            self._auto_go_done = True
            self.flash(f"Target {d:.0f} m from Base (≤ {d_go:.0f} m) -> automatic Let's go", 10000)
            print(f"[gui] auto Let's go: target {d:.1f} m from base (≤ {d_go:g} m)", flush=True)
            self.lets_go()

    def gz_auto(self, go_after_s: float = -1.0, stop_after_s: float = 0.0, quit_on_stop: bool = False,
                resume_after_s: float = -1.0) -> None:
        """Configure unattended Gazebo automation (auto Let's go, auto stop, auto resume, quit on stop)."""
        self._gz_go_after, self._gz_stop_after, self._gz_quit_on_stop = float(go_after_s), float(stop_after_s), bool(quit_on_stop)
        self._gz_resume_after = float(resume_after_s)

    def _gz_auto_step(self, now: float) -> None:
        if self._gz_go_t is None and self._gz_go_after >= 0.0:
            if not self.act_go.isEnabled():
                self._gz_ready_t = None
            elif self._gz_ready_t is None:
                self._gz_ready_t = now
            elif now - self._gz_ready_t >= self._gz_go_after:
                self._gz_go_t = now
                self.lets_go()
                print("[gui] Let's go sent (auto)", flush=True)
        if self._gz_go_t is not None and self._gz_stop_after > 0.0 and now - self._gz_go_t >= self._gz_stop_after:
            print(f"[gui] auto stop {self._gz_stop_after:.0f} s after Let's go", flush=True)
            self.stop_gazebo()

    def _apply_pending_setup(self) -> bool:
        """Apply any unapplied Setup tab edits before starting Gazebo."""
        pend = self.setup_panel.pending_changes()
        if not pend:
            return True
        msg = self._guard(lambda: self.s.set_target(**self.setup_panel.target_dict()))
        if not msg:
            return False
        self._sync_auto_cam()
        self._loaded(msg)
        self.flash("Setup changes applied before Start: " + ", ".join(sorted(pend)), 10000)
        return True

    def _set_gz_locked(self, on: bool) -> None:
        for w in (self.src_panel, self.src_panel.quick_box, self.setup_panel, self.param_panel,
                  self.drone_panel, self.drone_panel.quick_box, self.manual_panel):
            w.setEnabled(not on)
        # Mark Advanced tab locked while Gazebo runs; Mission stays partially active for Stop/Status/Log.
        idx_adv = self.ctrl_tabs.indexOf(self.adv_tabs)
        if idx_adv >= 0:
            t = self.ctrl_tabs.tabText(idx_adv).replace(" (locked)", "")
            self.ctrl_tabs.setTabText(idx_adv, t + (" (locked)" if on else ""))
            self.ctrl_tabs.setTabToolTip(idx_adv, "Locked while Gazebo runs: press Stop Gazebo, change, then Start again"
                                         if on else "")
        if on:
            self.flash("Parameters are locked while Gazebo runs — press Stop Gazebo to change them", 12000)
        for a in self._sim_only_actions:
            a.setVisible(not on)
        self.act_reset.setEnabled(not on)                 # Keep Start/Pause enabled to pause/resume Gazebo world
        self.act_start.setEnabled(True)
        self.act_pause.setEnabled(True)
        self.act_stop_gz.setVisible(on)
        self.act_stop_gz.setEnabled(on)
        self.gz_panel.set_running(on)
        self.src_panel.cmb_target.setEnabled(not on)

    def stop_gazebo(self) -> None:
        """Stop Gazebo/SITL/ROS in a background thread; _gz_tick finalizes cleanup when finished."""
        if not self.gz_mode or self._gz_stopping is not None:
            return
        link, proc = self.gz_link, self.gz_proc

        def work():
            try:
                link.close()
            finally:
                proc.stop()
        self._gz_stopping = threading.Thread(target=work, daemon=True)
        self._gz_stopping.start()
        self.gz_panel.set_status("Stopping Gazebo / SITL / ROS nodes…")
        self.gz_panel.btn_stop.setEnabled(False)
        self.act_stop_gz.setEnabled(False)

    def _gz_finish(self, note: str) -> None:
        self.gz_state = self.gz_link = None
        self._gz_stopping = None
        self._zoom_reset(False)
        self._set_gz_locked(False)
        self._restore_auto_hidden_settings()
        self.camera.clear("No camera image.\nStart the Gazebo simulation in the ‘Mission’ tab.")
        self.gz_panel.set_status(note)
        self.flash(note, 8000)
        self._draw(force_ui=True)
        print(f"[gui] {note}", flush=True)
        if self._gz_quit_on_stop:
            QTimer.singleShot(500, self.close)

    # --- Zoom (core/zoom.py, chase_node) ---
    def _build_zoom(self) -> QHBoxLayout:
        """Build the 0-100% bbox-height Zoom slider for Gazebo Follow-and-film mode."""
        from core.zoom import ZOOM_DEFAULT
        row = QHBoxLayout()
        row.addWidget(QLabel("Zoom"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(0, 100)
        self.zoom_slider.setValue(int(round(100 * ZOOM_DEFAULT)))
        self.zoom_slider.setToolTip("Desired target bounding-box height (% of the 1080-px image height), used by "
                                    "'Follow and film' (camera) after the approach:\nhigher -> the drone closes in, lower -> "
                                    "it backs off, keeping the bbox centred. Sent at Start and whenever you move it.\n"
                                    "Never closer than d_min (Drone tab). Gazebo only (needs the drone detector).")
        self.zoom_val = QLabel(f"{self.zoom_slider.value()} %")
        self.zoom_val.setMinimumWidth(40)
        self.zoom_info = QLabel("Gazebo only")
        self.zoom_info.setStyleSheet("color: gray")
        self.zoom_info.setWordWrap(True)
        self._zoom_sent: Optional[float] = None
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.timeout.connect(self._send_zoom)
        self.zoom_slider.valueChanged.connect(self._zoom_changed)
        self.zoom_slider.setEnabled(False)
        row.addWidget(self.zoom_slider, 1)
        row.addWidget(self.zoom_val)
        row.addWidget(self.zoom_info, 2)
        return row

    def _zoom_changed(self, v: int) -> None:
        self.zoom_val.setText(f"{v} %")
        self._zoom_timer.start(300)                        # Send 0.3 s after slider dragging pauses

    def _send_zoom(self) -> None:
        if self.gz_link is None:
            return
        frac = self.zoom_slider.value() / 100.0
        self.gz_link.set_zoom(frac)
        self._zoom_sent = frac
        print(f"[gui] zoom target {100 * frac:.0f} %", flush=True)

    def _zoom_reset(self, running: bool) -> None:
        from core.zoom import ZOOM_DEFAULT
        self._zoom_sent = None
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(round(100 * ZOOM_DEFAULT)))
        self.zoom_slider.blockSignals(False)
        self.zoom_val.setText(f"{self.zoom_slider.value()} %")
        self.zoom_slider.setEnabled(running)
        self.zoom_info.setText("bbox size target for Follow and film" if running else "Gazebo only")

    def _zoom_status_text(self) -> str:
        st = self.gz_state.status if self.gz_state is not None else {}
        d = self.gz_state.latest_detection() if self.gz_state is not None else None
        now = "—"
        if d is not None and d.get("bbox") is not None and d.get("height"):
            b = d["bbox"]
            now = f"{100 * (b[3] - b[1]) / d['height']:.1f} %"
        dist = st.get("follow_dist_m")
        dist = "—" if dist is None else f"{dist:.1f} m"
        b = st.get("vis_bias_enu")
        fr = "" if not b or not st.get("vis_updates") else f" · framing shift {math.hypot(*b):.1f} m"
        if st.get("zoom_target") is None:
            return f"bbox now {now} · follow distance {dist}{fr} · Follow and film: bbox -> slider %"
        return (f"bbox now {now} · target {100 * st['zoom_target']:.0f} % · follow distance {dist}{fr} · "
                f"{st.get('zoom_state', '')}")

    def _cam_tick(self) -> None:
        """Push the latest camera frame and detection to CameraView (skips unchanged frame versions)."""
        if self.gz_state is None or self._gz_stopping is not None:
            return
        img, t_img, ver = self.gz_state.latest_image()
        self.camera.set_frame(img, t_img, ver)
        self.camera.set_detection(self.gz_state.latest_detection())

    def _gz_tick(self) -> None:
        if self._gz_stopping is not None:
            if not self._gz_stopping.is_alive():
                rc = self.gz_proc.proc.returncode if self.gz_proc else None
                self.gz_panel.set_log(list(self.gz_proc.lines) if self.gz_proc else [])
                self._gz_finish(f"Gazebo stopped (exit {rc})")
            return
        self._cam_tick()
        t0 = time.perf_counter()
        self._draw()
        self._gz_draw_ms.append(1e3 * (time.perf_counter() - t0))
        now = time.perf_counter()
        if now - self._gz_last_panel >= 0.5:
            self._gz_last_panel = now
            s = self._last_snap
            self.gz_panel.set_log(list(self.gz_proc.lines)[-200:])
            st = self.gz_state.status
            fov = "—" if s is None or not math.isfinite(s.fov_fraction) else f"{100 * s.fov_fraction:.0f} %"
            arr = "—" if s is None or not math.isfinite(s.t_arrive_true_s) else f"{s.t_arrive_true_s:.1f} s"
            self.gz_panel.set_status(
                f"<b>Running</b> · sim t = {self.gz_state.t_now:.1f} s · phase {st.get('phase', '—')} · "
                f"EKF {'on' if st.get('tracking') else 'waiting'} · plan {st.get('plan_status') or '—'}<br>"
                f"camera {self.camera.fps():.1f} Hz · time to follow point (true target) {arr} · target in frame {fov}"
                if math.isfinite(self.camera.fps()) else
                f"<b>Running</b> · sim t = {self.gz_state.t_now:.1f} s · phase {st.get('phase', '—')} · waiting for camera…")
            self.zoom_info.setText(self._zoom_status_text())
            if self.gz_warnings:
                self.gz_panel.set_status(self.gz_panel.status.text() + "<br><span style='color:%s'>⚠ %s</span>"
                                         % (theme.WARNING, "<br>⚠ ".join(self.gz_warnings)))
            if self.gz_state.errors:
                self.gz_panel.set_status(self.gz_panel.status.text() + "<br><small>" + self.gz_state.errors[-1] + "</small>")
        if now - self._gz_last_cam_log >= 5.0:          # Periodic camera FPS and frame-time telemetry log
            n = self.gz_state.n_images
            if self._gz_last_cam_log > 0 and math.isfinite(self.camera.fps()):
                rx = (n - self._gz_last_n_images) / (now - self._gz_last_cam_log)
                d, pm = self._gz_draw_ms, self.camera.paint_ms
                print(f"[gui] camera received {rx:.1f} Hz · displayed {self.camera.fps():.1f} Hz · map draw "
                      f"{np.mean(d) if d else math.nan:.1f}/{max(d) if d else math.nan:.1f} ms (mean/max) · camera paint "
                      f"{np.mean(pm) if pm else math.nan:.1f}/{max(pm) if pm else math.nan:.1f} ms", flush=True)
                d.clear(); pm.clear()
            self._gz_last_cam_log, self._gz_last_n_images = now, n
        self._gz_auto_step(now)
        if self._gz_hold is None:
            self._auto_go_step(self._last_snap)
        self._gz_hold_step(now)
        if self._gz_stopping is not None:
            return
        if not self.gz_proc.running():
            self.gz_link.close()
            self.gz_panel.set_log(list(self.gz_proc.lines))
            self._gz_finish(f"Gazebo stack exited (code {self.gz_proc.proc.returncode}) — see the log below / "
                            f"{self._gz_plan.log_dir}")

    def closeEvent(self, e) -> None:
        if self.gz_mode or self._gz_stopping is not None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                if self._gz_stopping is not None:
                    self._gz_stopping.join(30)
                else:
                    self.gz_link.close()
                    self.gz_proc.stop()
            finally:
                QApplication.restoreOverrideCursor()
        self.tick_timer.stop()
        self.s.close()
        super().closeEvent(e)
