"""Busy indicators for work whose length is not known in advance.

BusyIndicator: text plus an endless progress bar (Camera tab and wizard intrinsics slide), hidden until shown.
set_button_busy: a button keeps its role colour and shows a spinner while its own action runs.
"""
from PySide6.QtCore import QObject, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QProgressBar

from core.language import tr
from ui.theme import color, set_role

SPINNER_STEP_MS = 80
SPINNER_STEP_DEG = 30


class BusyIndicator(QWidget):
    def __init__(self, text_key, parent=None):
        super().__init__(parent)
        self.text_key = text_key
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(4)
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setWordWrap(True)
        self.label.setStyleSheet("font-weight: bold; font-size: 13px;")
        set_role(self.label, status="running")
        layout.addWidget(self.label)
        self.bar = QProgressBar()
        # Range (0, 0) makes Qt animate the bar without a percentage.
        self.bar.setRange(0, 0)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        self.bar.setStyleSheet(f"QProgressBar {{ background-color: {color('surface.raised')}; border: none; border-radius: 4px; }}"
                               f"QProgressBar::chunk {{ background-color: {color('status.running')}; border-radius: 4px; }}")
        layout.addWidget(self.bar)
        self.retranslate()
        self.hide()

    def retranslate(self):
        self.label.setText(tr(self.text_key))


class ButtonSpinner(QObject):
    """Turning arc drawn as the button's icon. While a blocking call holds the GUI thread it shows one frame."""

    def __init__(self, button):
        super().__init__(button)
        self.button = button
        self.angle = 0
        self.saved_icon = QIcon()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.step)

    def start(self):
        if not self.timer.isActive():
            self.saved_icon = self.button.icon()
            self.angle = 0
            self.timer.start(SPINNER_STEP_MS)
        self.paint()

    def stop(self):
        if self.timer.isActive():
            self.timer.stop()
            self.button.setIcon(self.saved_icon)

    def step(self):
        self.angle = (self.angle + SPINNER_STEP_DEG) % 360
        self.paint()

    def paint(self):
        side = max(12, self.button.fontMetrics().height())
        ratio = self.button.devicePixelRatioF()
        pixmap = QPixmap(int(side * ratio), int(side * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        text = color("text.on_save") if self.button.property("variant") == "save" else color("text.strong")
        pen = QPen(QColor(text), max(2.0, side / 8))
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        margin = pen.widthF()
        # Qt angles are 1/16 degree, counter-clockwise; a 270-degree arc turning clockwise.
        painter.drawArc(QRectF(margin, margin, side - 2 * margin, side - 2 * margin), -self.angle * 16, 270 * 16)
        painter.end()
        icon = QIcon()
        # The button is disabled while busy; without a Disabled pixmap Qt would grey the spinner out.
        icon.addPixmap(pixmap, QIcon.Normal)
        icon.addPixmap(pixmap, QIcon.Disabled)
        self.button.setIcon(icon)
        self.button.setIconSize(QSize(side, side))


def set_button_busy(button, busy):
    """busy=True: block clicks (disable), keep the role colour (busy property) and show a spinner.
    busy=False: remove the spinner; enabling the button again is left to the caller, which knows when it may."""
    spinner = getattr(button, "busy_spinner", None)
    if busy:
        if spinner is None:
            spinner = button.busy_spinner = ButtonSpinner(button)
        button.setEnabled(False)
        spinner.start()
    elif spinner is not None:
        spinner.stop()
    set_role(button, busy="true" if busy else "")
