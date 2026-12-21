"""Before / after comparison view: drag the split line, wheel to zoom (around the cursor), drag to pan,
double-click to toggle fit / 100%. Modes: compare, before, after, correction map."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import QImage, QPainter, QPen, QColor, QFont
from PySide6.QtWidgets import QWidget


def to_qimage(a: np.ndarray | None) -> QImage | None:
    if a is None or isinstance(a, QImage):
        return a
    a = np.ascontiguousarray(a)
    h, w, _ = a.shape
    img = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    return img.copy()          # own the buffer


class CompareView(QWidget):
    zoomChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.before = self.after = self.cmap = None
        self.mode = "compare"
        self.split = 0.5
        self.scale = None          # None = fit
        self.center = QPointF(0, 0)   # image coords at the widget centre
        self._drag = None
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.message = "Open a folder or RAW files, then select a file"

    # ------------------------------------------------------------------ content
    def set_images(self, before, after, cmap):
        self.before, self.after, self.cmap = to_qimage(before), to_qimage(after), to_qimage(cmap)
        if self.before is not None:
            self.center = QPointF(self.before.width() / 2, self.before.height() / 2)
        self.update()

    def clear(self, message=""):
        self.before = self.after = self.cmap = None
        self.message = message
        self.update()

    def set_mode(self, mode):
        self.mode = mode
        self.update()

    def set_zoom(self, scale):
        self.scale = scale
        self.zoomChanged.emit(self._eff_scale())
        self.update()

    # ------------------------------------------------------------------ geometry
    def _img(self):
        return self.before

    def _eff_scale(self):
        img = self._img()
        if img is None:
            return 1.0
        if self.scale is None:
            return min(self.width() / img.width(), self.height() / img.height())
        return self.scale

    def _origin(self):
        """Widget position of image (0, 0)."""
        s = self._eff_scale()
        img = self._img()
        if self.scale is None:
            return QPointF((self.width() - img.width() * s) / 2, (self.height() - img.height() * s) / 2)
        return QPointF(self.width() / 2 - self.center.x() * s, self.height() / 2 - self.center.y() * s)

    def _split_x(self):
        img = self._img()
        o, s = self._origin(), self._eff_scale()
        return o.x() + self.split * img.width() * s

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(18, 18, 20))
        img = self._img()
        if img is None:
            p.setPen(QColor(160, 160, 170))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            return
        s, o = self._eff_scale(), self._origin()
        target = QRectF(o.x(), o.y(), img.width() * s, img.height() * s)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, s < 1.0)
        if self.mode == "compare" and self.after is not None:
            sx = self._split_x()
            p.save(); p.setClipRect(QRectF(0, 0, sx, self.height())); p.drawImage(target, self.before); p.restore()
            p.save(); p.setClipRect(QRectF(sx, 0, self.width() - sx, self.height())); p.drawImage(target, self.after); p.restore()
            p.setPen(QPen(QColor(255, 255, 255, 220), 2))
            p.drawLine(QPointF(sx, 0), QPointF(sx, self.height()))
            p.setFont(QFont(p.font().family(), 10, QFont.Weight.Bold))
            p.setPen(QColor(255, 255, 255))
            p.drawText(QPointF(sx - 70, 22), "before")
            p.drawText(QPointF(sx + 10, 22), "after")
        else:
            src = {"before": self.before, "after": self.after, "map": self.cmap}.get(self.mode) or self.before
            p.drawImage(target, src)
        p.setPen(QColor(220, 220, 220))
        p.drawText(QPointF(10, self.height() - 10), f"{s * 50:.0f}% of full resolution")

    # ------------------------------------------------------------------ interaction
    def mousePressEvent(self, e):
        if self._img() is None:
            return
        if self.mode == "compare" and abs(e.position().x() - self._split_x()) < 12:
            self._drag = ("split", None)
        elif self.scale is not None:
            self._drag = ("pan", (e.position(), QPointF(self.center)))
        elif self.mode == "compare":
            self._drag = ("split", None)
            self._set_split(e.position().x())

    def mouseMoveEvent(self, e):
        if self._img() is None:
            return
        if self.mode == "compare" and abs(e.position().x() - self._split_x()) < 12:
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif self.scale is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()
        if not self._drag:
            return
        kind, data = self._drag
        if kind == "split":
            self._set_split(e.position().x())
        else:
            start, c0 = data
            s = self._eff_scale()
            d = e.position() - start
            self.center = QPointF(c0.x() - d.x() / s, c0.y() - d.y() / s)
            self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def _set_split(self, x):
        img = self._img()
        o, s = self._origin(), self._eff_scale()
        self.split = float(np.clip((x - o.x()) / (img.width() * s), 0, 1))
        self.update()

    def wheelEvent(self, e):
        img = self._img()
        if img is None:
            return
        s0 = self._eff_scale()
        o0 = self._origin()
        pos = e.position()
        ix, iy = (pos.x() - o0.x()) / s0, (pos.y() - o0.y()) / s0      # image point under the cursor
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        s1 = float(np.clip(s0 * f, 0.05, 8.0))
        # keep the point under the cursor fixed
        self.scale = s1
        self.center = QPointF(ix - (pos.x() - self.width() / 2) / s1, iy - (pos.y() - self.height() / 2) / s1)
        self.zoomChanged.emit(s1)
        self.update()

    def mouseDoubleClickEvent(self, e):
        if self._img() is None:
            return
        if self.scale is None:
            o, s = self._origin(), self._eff_scale()
            self.center = QPointF((e.position().x() - o.x()) / s, (e.position().y() - o.y()) / s)
            self.scale = 2.0                       # previews are half resolution: 2x = 100%
        else:
            self.scale = None
        self.zoomChanged.emit(self._eff_scale())
        self.update()
