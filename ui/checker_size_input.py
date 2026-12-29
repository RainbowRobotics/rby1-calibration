"""Measured size of one printed checker (width, height), with a picture of what to measure.

Used on the wizard's print slide and in the Camera tab. Printers do not always print the board at 36 mm.
"""
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.language import tr
from core.storage import StoragePaths
from ui.theme import color, set_role


class CheckerSizeInput(QWidget):
    changed = Signal(float, float)
    PICTURE = "img/checker_size_guide.png"

    def __init__(self, calibrator, compact=False, parent=None):
        """compact: the picture opens from a button. Shown in the Camera tab, it shrank the whole app to 84 %."""
        super().__init__(parent)
        self.nominal_mm = calibrator.square_size
        self.range_mm = calibrator.checker_size_range()
        self.lbl_title = QLabel()
        self.lbl_title.setStyleSheet("font-size: 14px; font-weight: bold;")
        set_role(self.lbl_title, tone="section")
        self.labels, self.spins = [], []
        fields = QHBoxLayout()
        fields.setSpacing(8)
        for value in calibrator.checker_size:
            label = QLabel()
            label.setStyleSheet("font-size: 13px; font-weight: bold;")
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setRange(*self.range_mm)
            spin.setValue(value)
            spin.setSuffix(" mm")
            spin.setMinimumSize(105, 28)
            spin.setStyleSheet("font-size: 14px;")
            # A half-typed number must not be applied.
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._emit_changed)
            fields.addWidget(label)
            fields.addWidget(spin)
            self.labels.append(label)
            self.spins.append(spin)
        fields.addStretch()

        self.picture = self.lbl_guide = self.btn_guide = None
        if compact:
            layout = QVBoxLayout(self)
            layout.setSpacing(4)
            head = QHBoxLayout()
            head.addWidget(self.lbl_title)
            head.addStretch()
            self.btn_guide = QPushButton()
            self.btn_guide.setMinimumHeight(26)
            self.btn_guide.setStyleSheet("font-size: 11px; font-weight: bold; padding: 2px 10px;")
            set_role(self.btn_guide, variant="move")
            self.btn_guide.clicked.connect(lambda: self.guide_dialog().exec())
            head.addWidget(self.btn_guide)
            layout.addLayout(head)
            layout.addLayout(fields)
        else:
            layout = QHBoxLayout(self)
            layout.setSpacing(16)
            self.picture, self.lbl_guide = self._picture_label(400), self._guide_label()
            layout.addWidget(self.picture)
            side = QVBoxLayout()
            side.setSpacing(10)
            side.addStretch()
            side.addWidget(self.lbl_title)
            side.addWidget(self.lbl_guide)
            side.addLayout(fields)
            side.addStretch()
            layout.addLayout(side, 1)
        layout.setContentsMargins(0, 0, 0, 0)
        self.retranslate()

    def _picture_label(self, width):
        label = QLabel()
        pixmap = QPixmap(StoragePaths.asset(self.PICTURE))
        if pixmap.isNull():
            label.setText(f"[{self.PICTURE} not found]")
        else:
            label.setPixmap(pixmap.scaledToWidth(width, Qt.SmoothTransformation))
        label.setAlignment(Qt.AlignCenter)
        return label

    def _guide_label(self):
        label = QLabel(self._guide_text())
        label.setWordWrap(True)
        label.setStyleSheet(f"font-size: 14px; font-weight: bold; color: {color('text.emphasis')};")
        return label

    def _guide_text(self):
        return tr("main_tabs.checker_size_guide", nominal=f"{self.nominal_mm:g}",
                  low=f"{self.range_mm[0]:.1f}", high=f"{self.range_mm[1]:.1f}")

    def guide_dialog(self):
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle(tr("main_tabs.checker_size_title"))
        layout = QVBoxLayout(dialog)
        layout.setSpacing(12)
        layout.addWidget(self._picture_label(700))
        layout.addWidget(self._guide_label())
        close = QPushButton(tr("common.close"))
        close.setMinimumHeight(35)
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        return dialog

    def _emit_changed(self, _value):
        self.changed.emit(*(spin.value() for spin in self.spins))

    def set_values(self, width, height):
        """Show the values without emitting changed."""
        for spin, value in zip(self.spins, (width, height)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)

    def retranslate(self):
        self.lbl_title.setText(tr("main_tabs.checker_size_title"))
        for label, key in zip(self.labels, ("checker_width", "checker_height")):
            label.setText(tr(f"main_tabs.{key}"))
        if self.btn_guide is not None:
            self.btn_guide.setText(tr("main_tabs.checker_size_help"))
        if self.lbl_guide is not None:
            self.lbl_guide.setText(self._guide_text())
