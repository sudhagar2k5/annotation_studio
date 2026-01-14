"""Toolbar widget."""

from PySide6.QtWidgets import (
    QToolBar, QWidget, QHBoxLayout, QLabel, QSpinBox, QPushButton,
    QComboBox, QSizePolicy
)
from PySide6.QtCore import Qt, Signal

from ..app import AnnotationStudio
from ..core.annotation import CLASSES


class AnnotationToolbar(QToolBar):
    """Main toolbar for annotation tools."""

    new_box_requested = Signal(str)  # class_name
    frame_changed = Signal(int)  # frame index

    def __init__(self, app: AnnotationStudio, parent=None):
        super().__init__("Annotation Tools", parent)

        self.app = app
        self.setMovable(False)

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """Setup toolbar UI."""
        # Class selector for new boxes
        self.addWidget(QLabel("Class:"))
        self.class_combo = QComboBox()
        self.class_combo.addItems(CLASSES)
        self.class_combo.setMinimumWidth(100)
        self.addWidget(self.class_combo)

        # New box button
        self.btn_new_box = QPushButton("New Box (N)")
        self.btn_new_box.clicked.connect(self._on_new_box)
        self.addWidget(self.btn_new_box)

        self.addSeparator()

        # Frame navigation
        self.addWidget(QLabel("Frame:"))

        self.btn_prev = QPushButton("<")
        self.btn_prev.setFixedWidth(30)
        self.btn_prev.clicked.connect(lambda: self.app.prev_frame())
        self.addWidget(self.btn_prev)

        self.frame_spin = QSpinBox()
        self.frame_spin.setMinimum(0)
        self.frame_spin.setMaximum(0)
        self.frame_spin.valueChanged.connect(self._on_frame_spin_changed)
        self.addWidget(self.frame_spin)

        self.frame_label = QLabel("/ 0")
        self.addWidget(self.frame_label)

        self.btn_next = QPushButton(">")
        self.btn_next.setFixedWidth(30)
        self.btn_next.clicked.connect(lambda: self.app.next_frame())
        self.addWidget(self.btn_next)

        self.addSeparator()

        # Play/pause
        self.btn_play = QPushButton("Play")
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self._on_play_toggle)
        self.addWidget(self.btn_play)

        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.addWidget(spacer)

        # View toggles
        self.btn_bev = QPushButton("BEV")
        self.btn_bev.setCheckable(True)
        self.btn_bev.setChecked(True)
        self.addWidget(self.btn_bev)

        self.btn_grid = QPushButton("Grid")
        self.btn_grid.setCheckable(True)
        self.btn_grid.setChecked(True)
        self.addWidget(self.btn_grid)

        self.btn_annotations = QPushButton("Annotations")
        self.btn_annotations.setCheckable(True)
        self.btn_annotations.setChecked(True)
        self.addWidget(self.btn_annotations)

    def _connect_signals(self):
        """Connect signals."""
        self.app.project_loaded.connect(self._on_project_loaded)
        self.app.frame_changed.connect(self._on_frame_updated)

    def _on_project_loaded(self, path: str):
        """Handle project loaded."""
        if self.app.project:
            self.frame_spin.setMaximum(max(0, self.app.project.frame_count - 1))
            self.frame_label.setText(f"/ {self.app.project.frame_count}")

    def _on_frame_updated(self, frame_id: str):
        """Handle frame change."""
        if self.app.project:
            self.frame_spin.blockSignals(True)
            self.frame_spin.setValue(self.app.project.current_frame_idx)
            self.frame_spin.blockSignals(False)

    def _on_frame_spin_changed(self, value: int):
        """Handle frame spinbox change."""
        self.app.go_to_frame(value)

    def _on_new_box(self):
        """Handle new box button."""
        class_name = self.class_combo.currentText()
        self.new_box_requested.emit(class_name)

    def _on_play_toggle(self, checked: bool):
        """Handle play/pause toggle."""
        # TODO: Implement playback
        self.btn_play.setText("Pause" if checked else "Play")

    def get_selected_class(self) -> str:
        """Get currently selected class."""
        return self.class_combo.currentText()
