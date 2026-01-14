"""Properties panel for editing selected object."""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
    QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox,
    QTextEdit, QGroupBox, QPushButton
)
from PySide6.QtCore import Qt, Signal

from typing import Optional
import numpy as np
from ..app import AnnotationStudio
from ..core.annotation import CLASSES, Box3D


class PropertiesPanel(QWidget):
    """Panel for editing properties of selected object."""

    def __init__(self, app: AnnotationStudio):
        super().__init__()

        self.app = app
        self._updating = False  # Prevent recursive updates

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """Setup the UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Header
        header = QLabel("Properties")
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

        # Form layout
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)

        # Class dropdown
        self.class_combo = QComboBox()
        self.class_combo.addItems(CLASSES)
        self.class_combo.currentTextChanged.connect(self._on_class_changed)
        form.addRow("Class:", self.class_combo)

        # Track ID
        self.track_edit = QLineEdit()
        self.track_edit.setPlaceholderText("e.g., T001")
        self.track_edit.editingFinished.connect(self._on_track_changed)
        form.addRow("Track ID:", self.track_edit)

        # Occlusion (0.0-1.0: 0=visible, 1=fully occluded/exited FOV)
        self.occlusion_spin = QDoubleSpinBox()
        self.occlusion_spin.setRange(0.0, 1.0)
        self.occlusion_spin.setDecimals(2)
        self.occlusion_spin.setSingleStep(0.05)
        self.occlusion_spin.setToolTip("0.0 = fully visible, 1.0 = fully occluded/exited FOV")
        self.occlusion_spin.valueChanged.connect(self._on_occlusion_changed)
        form.addRow("Occlusion:", self.occlusion_spin)

        layout.addLayout(form)

        # 3D Box group
        box_group = QGroupBox("3D Box")
        box_layout = QFormLayout()

        # Center
        center_layout = QHBoxLayout()
        self.center_x = QDoubleSpinBox()
        self.center_x.setRange(-1000, 1000)
        self.center_x.setDecimals(2)
        self.center_x.setSingleStep(0.1)
        self.center_x.valueChanged.connect(self._on_box_changed)
        center_layout.addWidget(QLabel("X:"))
        center_layout.addWidget(self.center_x)

        self.center_y = QDoubleSpinBox()
        self.center_y.setRange(-1000, 1000)
        self.center_y.setDecimals(2)
        self.center_y.setSingleStep(0.1)
        self.center_y.valueChanged.connect(self._on_box_changed)
        center_layout.addWidget(QLabel("Y:"))
        center_layout.addWidget(self.center_y)

        self.center_z = QDoubleSpinBox()
        self.center_z.setRange(-100, 100)
        self.center_z.setDecimals(2)
        self.center_z.setSingleStep(0.1)
        self.center_z.valueChanged.connect(self._on_box_changed)
        center_layout.addWidget(QLabel("Z:"))
        center_layout.addWidget(self.center_z)

        box_layout.addRow("Center:", center_layout)

        # Dimensions
        dims_layout = QHBoxLayout()
        self.dim_l = QDoubleSpinBox()
        self.dim_l.setRange(0.1, 50)
        self.dim_l.setDecimals(2)
        self.dim_l.setSingleStep(0.1)
        self.dim_l.valueChanged.connect(self._on_box_changed)
        dims_layout.addWidget(QLabel("L:"))
        dims_layout.addWidget(self.dim_l)

        self.dim_w = QDoubleSpinBox()
        self.dim_w.setRange(0.1, 50)
        self.dim_w.setDecimals(2)
        self.dim_w.setSingleStep(0.1)
        self.dim_w.valueChanged.connect(self._on_box_changed)
        dims_layout.addWidget(QLabel("W:"))
        dims_layout.addWidget(self.dim_w)

        self.dim_h = QDoubleSpinBox()
        self.dim_h.setRange(0.1, 50)
        self.dim_h.setDecimals(2)
        self.dim_h.setSingleStep(0.1)
        self.dim_h.valueChanged.connect(self._on_box_changed)
        dims_layout.addWidget(QLabel("H:"))
        dims_layout.addWidget(self.dim_h)

        box_layout.addRow("Size:", dims_layout)

        # Rotation (yaw)
        self.yaw_spin = QDoubleSpinBox()
        self.yaw_spin.setRange(-180, 180)
        self.yaw_spin.setDecimals(1)
        self.yaw_spin.setSingleStep(5)
        self.yaw_spin.setSuffix("°")
        self.yaw_spin.valueChanged.connect(self._on_box_changed)
        box_layout.addRow("Yaw:", self.yaw_spin)

        box_group.setLayout(box_layout)
        layout.addWidget(box_group)

        # Attributes group
        attr_group = QGroupBox("Attributes")
        attr_layout = QVBoxLayout()

        self.attr_stationary = QCheckBox("Stationary")
        self.attr_stationary.stateChanged.connect(self._on_attr_changed)
        attr_layout.addWidget(self.attr_stationary)

        self.attr_sitting = QCheckBox("Sitting")
        self.attr_sitting.stateChanged.connect(self._on_attr_changed)
        attr_layout.addWidget(self.attr_sitting)

        self.attr_group = QCheckBox("In Group")
        self.attr_group.stateChanged.connect(self._on_attr_changed)
        attr_layout.addWidget(self.attr_group)

        attr_group.setLayout(attr_layout)
        layout.addWidget(attr_group)

        # Notes
        notes_layout = QVBoxLayout()
        notes_layout.addWidget(QLabel("Notes:"))
        self.notes_edit = QTextEdit()
        self.notes_edit.setMaximumHeight(60)
        self.notes_edit.textChanged.connect(self._on_notes_changed)
        notes_layout.addWidget(self.notes_edit)
        layout.addLayout(notes_layout)

        # Stretch at bottom
        layout.addStretch()

        # Initialize as disabled
        self._set_enabled(False)

    def _connect_signals(self):
        """Connect signals."""
        self.app.object_selected.connect(self._on_selection_changed)
        self.app.object_modified.connect(self._on_object_modified)

    def _set_enabled(self, enabled: bool):
        """Enable/disable all controls."""
        self.class_combo.setEnabled(enabled)
        self.track_edit.setEnabled(enabled)
        self.occlusion_spin.setEnabled(enabled)
        self.center_x.setEnabled(enabled)
        self.center_y.setEnabled(enabled)
        self.center_z.setEnabled(enabled)
        self.dim_l.setEnabled(enabled)
        self.dim_w.setEnabled(enabled)
        self.dim_h.setEnabled(enabled)
        self.yaw_spin.setEnabled(enabled)
        self.attr_stationary.setEnabled(enabled)
        self.attr_sitting.setEnabled(enabled)
        self.attr_group.setEnabled(enabled)
        self.notes_edit.setEnabled(enabled)

    def _on_selection_changed(self, object_id: str):
        """Handle selection change."""
        if object_id:
            self._load_object(self.app.selected_object)
            self._set_enabled(True)
        else:
            self._clear()
            self._set_enabled(False)

    def _on_object_modified(self, frame_id: str, object_id: str):
        """Handle object modification."""
        if self.app.selected_object and self.app.selected_object.object_id == object_id:
            self._load_object(self.app.selected_object)

    def _load_object(self, obj):
        """Load object properties into UI."""
        if not obj:
            return

        self._updating = True

        # Class
        idx = self.class_combo.findText(obj.class_name)
        if idx >= 0:
            self.class_combo.setCurrentIndex(idx)

        # Track ID
        self.track_edit.setText(obj.track_id or "")

        # Occlusion
        self.occlusion_spin.setValue(float(obj.occlusion))

        # 3D Box
        self.center_x.setValue(obj.box_3d.center[0])
        self.center_y.setValue(obj.box_3d.center[1])
        self.center_z.setValue(obj.box_3d.center[2])

        self.dim_l.setValue(obj.box_3d.dimensions[0])
        self.dim_w.setValue(obj.box_3d.dimensions[1])
        self.dim_h.setValue(obj.box_3d.dimensions[2])

        self.yaw_spin.setValue(np.degrees(obj.box_3d.rotation[2]))

        # Attributes
        self.attr_stationary.setChecked(obj.attributes.get("stationary", False))
        self.attr_sitting.setChecked(obj.attributes.get("sitting", False))
        self.attr_group.setChecked(obj.attributes.get("group", False))

        # Notes
        self.notes_edit.setPlainText(obj.notes)

        self._updating = False

    def _clear(self):
        """Clear all fields."""
        self._updating = True

        self.class_combo.setCurrentIndex(0)
        self.track_edit.clear()
        self.occlusion_spin.setValue(0.0)
        self.center_x.setValue(0)
        self.center_y.setValue(0)
        self.center_z.setValue(0)
        self.dim_l.setValue(0.6)
        self.dim_w.setValue(0.6)
        self.dim_h.setValue(1.8)
        self.yaw_spin.setValue(0)
        self.attr_stationary.setChecked(False)
        self.attr_sitting.setChecked(False)
        self.attr_group.setChecked(False)
        self.notes_edit.clear()

        self._updating = False

    def _on_class_changed(self, text: str):
        """Handle class change."""
        if self._updating or not self.app.selected_object:
            return
        self.app.modify_object(self.app.selected_object.object_id, class_name=text)

    def _on_track_changed(self):
        """Handle track ID change."""
        if self._updating or not self.app.selected_object:
            return
        track_id = self.track_edit.text().strip() or None
        self.app.modify_object(self.app.selected_object.object_id, track_id=track_id)

    def _on_occlusion_changed(self, value: float):
        """Handle occlusion change (0.0-1.0 continuous value)."""
        if self._updating or not self.app.selected_object:
            return
        self.app.modify_object(self.app.selected_object.object_id, occlusion=value)

    def _on_box_changed(self):
        """Handle box parameter change."""
        if self._updating or not self.app.selected_object:
            return

        new_box = Box3D(
            center=np.array([
                self.center_x.value(),
                self.center_y.value(),
                self.center_z.value()
            ]),
            dimensions=np.array([
                self.dim_l.value(),
                self.dim_w.value(),
                self.dim_h.value()
            ]),
            rotation=np.array([
                0, 0, np.radians(self.yaw_spin.value())
            ])
        )

        self.app.modify_object(self.app.selected_object.object_id, box_3d=new_box)

    def _on_attr_changed(self):
        """Handle attribute change."""
        if self._updating or not self.app.selected_object:
            return

        attributes = {
            "stationary": self.attr_stationary.isChecked(),
            "sitting": self.attr_sitting.isChecked(),
            "group": self.attr_group.isChecked()
        }

        self.app.modify_object(self.app.selected_object.object_id, attributes=attributes)

    def _on_notes_changed(self):
        """Handle notes change."""
        if self._updating or not self.app.selected_object:
            return

        # Use a timer to avoid too many updates while typing
        # For now, just update directly
        notes = self.notes_edit.toPlainText()
        self.app.modify_object(self.app.selected_object.object_id, notes=notes)
