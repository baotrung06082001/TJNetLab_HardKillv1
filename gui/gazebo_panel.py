from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
                               QVBoxLayout, QWidget)

from . import theme
from .gazebo_launch import GazeboOptions
from .panels import CollapsibleBox


class GazeboPanel(QWidget):
    startRequested = Signal(object)               # GazeboOptions
    stopRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, target_combo: Optional[QComboBox] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        g = QGroupBox("Gazebo simulation")
        f = QFormLayout(g)
        f.setContentsMargins(8, 6, 8, 6)
        f.setSpacing(4)
        self.cmb_vehicle = QComboBox()
        self.cmb_vehicle.addItem("iris (1.7 kg, TWR ~2)", "iris")
        self.cmb_vehicle.addItem("KSISR (FPV 3.5 kg, TWR 5.5, 47 m/s)", "ksisr")
        self.cmb_vehicle.setToolTip("Drone model in Gazebo + its ArduCopter parameters.\n"
                                    "KSISR (CdA 0.10 m²) measured in SITL: 47.5 m/s level at 78° tilt, static TWR 5.5, hover 14 % throttle.")
        f.addRow("Vehicle", self.cmb_vehicle)
        if target_combo is not None:
            f.addRow("Target", target_combo)

        chk_row = QHBoxLayout()
        self.cb_window = QCheckBox("Gazebo window")
        self.cb_window.setToolTip("Off = headless Gazebo (camera still rendered, less CPU/GPU)")
        self.cb_detect = QCheckBox("YOLO detector (GPU)")
        self.cb_detect.setChecked(True)
        self.cb_detect.setToolTip("Runs 'Drone Detection' (YOLOv8s + SAHI + OC-SORT) on the Gazebo camera and draws its bounding "
                                  "box in the camera view.")
        chk_row.addWidget(self.cb_window)
        chk_row.addWidget(self.cb_detect)
        f.addRow(chk_row)

        more = CollapsibleBox("More Gazebo options", expanded=False)
        self.cb_safe = QCheckBox("SITL measured vehicle dynamics")
        self.cb_safe.setChecked(True)
        self.cb_safe.setToolTip("On: v_max, a_max, tilt, drag… match the selected Gazebo drone (iris: 'standard' preset, "
                                "~25 m/s, 35°; KSISR: 46 m/s, 78°, measured); offsets, camera, horizon, d_min still from Drone.\n"
                                "Off: use the Drone tab dynamics as they are.")
        self.cb_rviz = QCheckBox("Open RViz")
        more.add_widget(self.cb_safe)
        more.add_widget(self.cb_rviz)
        f.addRow(more)

        row = QHBoxLayout()
        self.btn_start = QPushButton("Start Gazebo")
        self.btn_start.setMinimumHeight(32)
        self.btn_start.setStyleSheet(theme.button_style(theme.SUCCESS, "#a8d5b9", 13))
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setMinimumHeight(32)
        self.btn_stop.setStyleSheet(theme.button_style(theme.DANGER, "#e8a9a9", 13))
        self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_start, 2)
        row.addWidget(self.btn_stop, 1)
        f.addRow(row)

        self.status = QLabel("Stopped")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow(self.status)

        self.log_box = CollapsibleBox("Gazebo log", expanded=False)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setMaximumHeight(130)
        mono = QFont(theme.mono_font_family())
        mono.setPointSizeF(8.0)
        self.log.setFont(mono)
        self.log_box.add_widget(self.log)
        f.addRow(self.log_box)
        lay.addWidget(g)

        self.btn_start.clicked.connect(lambda: self.startRequested.emit(self.options()))
        self.btn_stop.clicked.connect(self.stopRequested.emit)

    log_dir = GazeboOptions().log_dir          # Overridable via CLI (--gz-log-dir)

    def options(self) -> GazeboOptions:
        return GazeboOptions(show_gazebo=self.cb_window.isChecked(), rviz=self.cb_rviz.isChecked(),
                             sitl_safe_dynamics=self.cb_safe.isChecked(), vehicle=self.cmb_vehicle.currentData(),
                             detect="gpu" if self.cb_detect.isChecked() else "", log_dir=self.log_dir)

    def set_vehicle(self, name: str) -> None:
        i = self.cmb_vehicle.findData(name)
        if i < 0:
            raise ValueError(f"unknown vehicle: {name}")
        self.cmb_vehicle.setCurrentIndex(i)

    def set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        for w in (self.cmb_vehicle, self.cb_window, self.cb_rviz, self.cb_safe, self.cb_detect):
            w.setEnabled(not running)

    def set_unavailable(self, reason: str) -> None:
        self.btn_start.setEnabled(False)
        self.status.setText("ROS 2 is not available in this Python process — start the GUI with "
                            "<b>bash scripts/run_gui.sh</b>.<br><small>" + reason + "</small>")

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def set_log(self, lines) -> None:
        text = "\n".join(lines)
        if text != self.log.toPlainText():
            self.log.setPlainText(text)
            sb = self.log.verticalScrollBar()
            sb.setValue(sb.maximum())
