"""Advanced > Step 1 performance check (user, 2026-12-02): arms, a ready/sweep x J5/J3/J6/marker table, one run button.

Only collects the selection; the run itself is core's "step1_check" sequence, which applies nothing.
"""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.calibration.sequences.performance_check import CHECK_ARMS, CHECK_JOINTS, CHECK_ROWS
from core.language import tr
from ui.theme import set_role

KEY = "main_tabs.perf_check."


class PerformanceCheckPanel(QWidget):
    run_requested = Signal(list, list)      # arms, [(row, joint)]

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.lbl_title = QLabel()
        self.lbl_title.setWordWrap(True)
        set_role(self.lbl_title, status="idle")
        layout.addWidget(self.lbl_title)

        arm_row = QHBoxLayout()
        self.lbl_arms = QLabel()
        arm_row.addWidget(self.lbl_arms)
        self.arm_boxes = {arm: QCheckBox() for arm in CHECK_ARMS}
        for box in self.arm_boxes.values():
            box.setChecked(True)
            arm_row.addWidget(box)
        arm_row.addStretch()
        layout.addLayout(arm_row)

        grid = QGridLayout()
        self.joint_labels = {}
        for col, joint in enumerate(CHECK_JOINTS, start=1):
            self.joint_labels[joint] = QLabel()
            grid.addWidget(self.joint_labels[joint], 0, col, alignment=Qt.AlignCenter)
        self.row_labels, self.cells = {}, {}
        for r, row in enumerate(CHECK_ROWS, start=1):
            self.row_labels[row] = QLabel()
            grid.addWidget(self.row_labels[row], r, 0)
            for col, joint in enumerate(CHECK_JOINTS, start=1):
                box = QCheckBox()
                box.toggled.connect(lambda on, row=row, joint=joint: self._keep_sweep_with_ready(row, joint, on))
                self.cells[(row, joint)] = box
                grid.addWidget(box, r, col, alignment=Qt.AlignCenter)
        layout.addLayout(grid)

        self.btn_run = QPushButton()
        self.btn_run.setStyleSheet("font-weight: bold; border-radius: 4px;")
        set_role(self.btn_run, variant="run")
        self.btn_run.clicked.connect(self._on_run)
        layout.addWidget(self.btn_run)
        self.lbl_note = QLabel()
        self.lbl_note.setWordWrap(True)
        set_role(self.lbl_note, status="idle")
        layout.addWidget(self.lbl_note)
        layout.addStretch()
        self.retranslate()

    def _keep_sweep_with_ready(self, row, joint, on):
        # A sweep starts from wherever the arm is, so it always comes with its ready pose.
        if row == "sweep" and on:
            self.cells[("ready", joint)].setChecked(True)
        elif row == "ready" and not on:
            self.cells[("sweep", joint)].setChecked(False)

    def selection(self):
        arms = [arm for arm in CHECK_ARMS if self.arm_boxes[arm].isChecked()]
        cells = [cell for cell, box in self.cells.items() if box.isChecked()]
        return arms, cells

    def _on_run(self):
        arms, cells = self.selection()
        if not arms or not cells:
            self.lbl_note.setText(tr(KEY + "nothing_selected"))
            set_role(self.lbl_note, status="warning")
            return
        self.lbl_note.setText(tr(KEY + "note"))
        set_role(self.lbl_note, status="idle")
        self.run_requested.emit(arms, cells)

    def retranslate(self):
        self.lbl_title.setText(tr(KEY + "title"))
        self.lbl_arms.setText(tr(KEY + "arms"))
        for arm, box in self.arm_boxes.items():
            box.setText(tr(KEY + f"arm_{arm}"))
        for joint, lbl in self.joint_labels.items():
            lbl.setText(tr(KEY + "marker") if joint == "marker" else joint)
        for row, lbl in self.row_labels.items():
            lbl.setText(tr(KEY + f"row_{row}"))
        self.btn_run.setText(tr(KEY + "run"))
        self.lbl_note.setText(tr(KEY + "note"))
