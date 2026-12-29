"""Slide switch for settings that take effect at once (2026-12-02, user).

A QCheckBox underneath, so toggled/stateChanged, isChecked, setChecked and blockSignals behave exactly as
before; only the painting differs. Confirmations and choices that open a panel stay check boxes (ui.md).
"""
from PySide6.QtCore import Property, QEasingCurve, QPropertyAnimation, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import QCheckBox

from ui.theme import color

TRACK_W, TRACK_H, THUMB, GAP, RING = 36, 20, 16, 8, 2
ANIMATION_MS = 120
KEYBOARD_REASONS = (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason)


def blend(a, b, t):
    a, b = QColor(a), QColor(b)
    return QColor(round(a.red() + (b.red() - a.red()) * t), round(a.green() + (b.green() - a.green()) * t),
                  round(a.blue() + (b.blue() - a.blue()) * t))


class ToggleSwitch(QCheckBox):
    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)
        self._offset = 0.0
        self.keyboard_focus = False
        self.animation = QPropertyAnimation(self, b"offset", self)
        self.animation.setDuration(ANIMATION_MS)
        self.animation.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self.slide)

    def get_offset(self):
        return self._offset

    def set_offset(self, value):
        self._offset = value
        self.update()

    offset = Property(float, get_offset, set_offset)

    def slide(self, checked):
        self.animation.stop()
        if not self.isVisible():
            # Set while the window is being built or on a hidden slide: no slide to watch.
            self.set_offset(1.0 if checked else 0.0)
            return
        self.animation.setStartValue(self._offset)
        self.animation.setEndValue(1.0 if checked else 0.0)
        self.animation.start()

    def sizeHint(self):
        text_w = self.fontMetrics().horizontalAdvance(self.text()) if self.text() else 0
        height = max(TRACK_H, self.fontMetrics().height()) + 2 * RING
        return QSize(TRACK_W + 2 * RING + (GAP + text_w if text_w else 0), height)

    def minimumSizeHint(self):
        return self.sizeHint()

    def hitButton(self, pos):
        # The whole switch and its label toggle, as with a check box label.
        return self.rect().contains(pos)

    def focusInEvent(self, event):
        # Ring only for keyboard focus (focus-visible); a mouse click also focuses the switch.
        self.keyboard_focus = event.reason() in KEYBOARD_REASONS
        super().focusInEvent(event)

    def focusOutEvent(self, event):
        self.keyboard_focus = False
        super().focusOutEvent(event)

    def paintEvent(self, event):
        if self.animation.state() != QPropertyAnimation.Running:
            # setChecked under blockSignals sends no toggled; follow the state without animating.
            self._offset = 1.0 if self.isChecked() else 0.0
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        track = QRectF(RING, (self.height() - TRACK_H) / 2, TRACK_W, TRACK_H)
        if self.isEnabled():
            track_color = blend(color("surface.border_strong"), color("control.check.fill"), self._offset)
            thumb_color = QColor(color("text.strong"))
        else:
            track_color, thumb_color = QColor(color("surface.disabled")), QColor(color("text.disabled"))
        if self.hasFocus() and self.keyboard_focus:
            painter.setPen(QPen(QColor(color("tone.value")), 1.5))
            painter.setBrush(Qt.NoBrush)
            ring = track.adjusted(-RING + 0.5, -RING + 0.5, RING - 0.5, RING - 0.5)
            painter.drawRoundedRect(ring, ring.height() / 2, ring.height() / 2)
        painter.setPen(Qt.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(track, TRACK_H / 2, TRACK_H / 2)
        margin = (TRACK_H - THUMB) / 2
        x = track.left() + margin + (TRACK_W - THUMB - 2 * margin) * self._offset
        painter.setBrush(thumb_color)
        painter.drawEllipse(QRectF(x, track.top() + margin, THUMB, THUMB))
        if self.text():
            group = QPalette.Active if self.isEnabled() else QPalette.Disabled
            painter.setPen(self.palette().color(group, QPalette.WindowText) if self.isEnabled()
                           else QColor(color("text.disabled")))
            painter.setFont(self.font())
            text_rect = self.rect().adjusted(int(track.right()) + GAP, 0, 0, 0)
            painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, self.text())
        painter.end()
