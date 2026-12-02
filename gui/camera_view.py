from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme

DET_STALE_S = 0.6        # Hide bounding boxes older than this relative to the displayed frame
DET_COLOR = QColor(40, 230, 90)


def bbox_to_widget(bbox, img_w: int, img_h: int, r: QRectF, det_w: Optional[int] = None,
                   det_h: Optional[int] = None) -> QRectF:
    """Map detector bbox [x1, y1, x2, y2] in det_w x det_h pixels into widget rect r."""
    dw, dh = det_w or img_w, det_h or img_h
    sx, sy = r.width() / dw, r.height() / dh
    x1, y1, x2, y2 = bbox
    return QRectF(r.left() + x1 * sx, r.top() + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)


class CameraView(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img: Optional[QImage] = None
        self._buf: Optional[np.ndarray] = None            # Keep backing numpy buffer alive for QImage
        self._t = math.nan
        self._version = -1
        self._arrivals: deque = deque(maxlen=61)      # ~1 s window at 60.3 Hz
        self.title = "Camera"
        self.hint = "No camera image.\nStart the Gazebo simulation in the ‘Gazebo’ tab."
        self.crosshair = True
        self._det: Optional[dict] = None
        self._det_arrivals: deque = deque(maxlen=30)
        self.paint_ms: list = []                          # paintEvent durations in ms for performance logging

    @property
    def has_image(self) -> bool:
        return self._img is not None

    def fps(self) -> float:
        a = self._arrivals
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) >= 2 and a[-1] > a[0] else math.nan

    def set_frame(self, rgb: Optional[np.ndarray], t_s: float = math.nan, version: int = 0) -> None:
        """Display an HxWx3 uint8 RGB frame, skipping redundant updates with the same version."""
        if rgb is None:
            if self._img is not None:
                self._img, self._buf, self._version = None, None, -1
                self.update()
            return
        if version == self._version:
            return
        self._version = version
        buf = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = buf.shape[:2]
        self._buf = buf
        self._img = QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888)
        self._t = t_s
        self._arrivals.append(time.monotonic())
        self.update()

    def set_detection(self, det: Optional[dict]) -> None:
        """Set the latest detector result dict (from codec.detection_from_json), or None."""
        if det is self._det:
            return
        if det is not None and (self._det is None or det.get("n") != self._det.get("n")):
            self._det_arrivals.append(time.monotonic())
        self._det = det
        self.update()

    def det_fps(self) -> float:
        a = self._det_arrivals
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) >= 2 and a[-1] > a[0] else math.nan

    def visible_bbox(self) -> Optional[list]:
        """Return the bounding box to draw, or None if missing or older than DET_STALE_S."""
        d = self._det
        if d is None or d.get("bbox") is None:
            return None
        if math.isfinite(self._t) and abs(self._t - float(d["t"])) > DET_STALE_S:
            return None
        return d["bbox"]

    def clear(self, hint: Optional[str] = None) -> None:
        if hint is not None:
            self.hint = hint
        self._img, self._buf, self._version = None, None, -1
        self._arrivals.clear()
        self._det = None
        self._det_arrivals.clear()
        self.update()

    def paintEvent(self, e) -> None:
        t0 = time.perf_counter()
        self._paint(e)
        if len(self.paint_ms) < 2000:
            self.paint_ms.append(1e3 * (time.perf_counter() - t0))

    def _paint(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#1b1f24"))
        if self._img is None:
            p.setPen(QColor("#c9d1d9"))
            p.drawText(self.rect(), Qt.AlignCenter, self.hint)
            p.end()
            return
        W, H = self.width(), self.height()
        iw, ih = self._img.width(), self._img.height()
        k = min(W / iw, H / ih)
        r = QRectF((W - iw * k) / 2, (H - ih * k) / 2, iw * k, ih * k)
        p.drawImage(r, self._img)
        if self.crosshair:
            pen = QPen(QColor(255, 255, 255, 140), 1)
            p.setPen(pen)
            cx, cy = r.center().x(), r.center().y()
            p.drawLine(int(cx - 12), int(cy), int(cx + 12), int(cy))
            p.drawLine(int(cx), int(cy - 12), int(cx), int(cy + 12))
        f = QFont(theme.ui_font_family())
        f.setPointSizeF(9.0)
        f.setBold(True)
        p.setFont(f)
        self._paint_detection(p, r, iw, ih)
        fps = self.fps()
        txt = f"{self.title}   {iw}×{ih}" + (f"   t = {self._t:.1f} s" if math.isfinite(self._t) else "") + \
              (f"   {fps:.1f} Hz" if math.isfinite(fps) else "")
        br = p.fontMetrics().boundingRect(txt)
        box = QRectF(r.left() + 6, r.top() + 6, br.width() + 12, br.height() + 6)
        p.fillRect(box, QColor(0, 0, 0, 150))
        p.setPen(QColor("white"))
        p.drawText(box, Qt.AlignCenter, txt)
        p.end()

    def _paint_detection(self, p: QPainter, r: QRectF, iw: int, ih: int) -> None:
        d = self._det
        if d is None:
            return
        bb = self.visible_bbox()
        if bb is not None:
            rect = bbox_to_widget(bb, iw, ih, r, d.get("width"), d.get("height"))
            if rect.width() < 16 or rect.height() < 16:       # Enforce a minimum 16 px box around distant tiny targets
                c = rect.center()
                w, h = max(rect.width(), 16.0), max(rect.height(), 16.0)
                rect = QRectF(c.x() - w / 2, c.y() - h / 2, w, h)
            p.setPen(QPen(DET_COLOR, 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect)
            lab = "drone" + (f" {d['conf']:.2f}" if d.get("conf") is not None else "") + \
                  (f" #{d['track_id']}" if d.get("track_id") is not None else "")
            br = p.fontMetrics().boundingRect(lab)
            lb = QRectF(rect.left(), max(r.top(), rect.top() - br.height() - 6), br.width() + 10, br.height() + 4)
            p.fillRect(lb, QColor(0, 0, 0, 160))
            p.setPen(DET_COLOR)
            p.drawText(lb, Qt.AlignCenter, lab)
        fps = self.det_fps()
        txt = f"detector: {d.get('state', '?')}" + (f"   {fps:.1f} Hz" if math.isfinite(fps) else "") + \
              (f"   {d['pipeline_ms']:.0f} ms" if d.get("pipeline_ms") is not None else "")
        br = p.fontMetrics().boundingRect(txt)
        box = QRectF(r.left() + 6, r.bottom() - br.height() - 12, br.width() + 12, br.height() + 6)
        p.fillRect(box, QColor(0, 0, 0, 150))
        p.setPen(DET_COLOR if bb is not None else QColor("white"))
        p.drawText(box, Qt.AlignCenter, txt)
