"""Calibration tool for manual camera-to-LiDAR alignment."""

from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QGroupBox, QListWidget, QSplitter,
    QWidget, QMessageBox, QComboBox
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QColor, QPen, QBrush
import numpy as np
from typing import Optional, List, Tuple


class CalibrationPoint:
    """A calibration point pair (2D camera -> 3D LiDAR)."""
    def __init__(self, camera_id: int, bbox_center: Tuple[float, float],
                 lidar_pos: Tuple[float, float], class_name: str,
                 current_3d: Tuple[float, float] = (0, 0)):
        self.camera_id = camera_id
        self.bbox_center = bbox_center
        self.lidar_pos = lidar_pos
        self.class_name = class_name
        self.current_3d = current_3d


class LidarCalibView(QWidget):
    """LiDAR view for calibration - allows clicking to set position."""

    position_clicked = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 400)
        self._points = None
        self._zoom = 8.0
        self._pan_x = 0
        self._pan_y = 0
        self._marker_pos = None
        self._target_pos = None
        self._status_text = "No data loaded"

    def set_points(self, points: np.ndarray):
        self._points = points
        self._status_text = f"Loaded {len(points)} points"
        self.update()

    def set_marker(self, x: float, y: float):
        self._marker_pos = (x, y)
        self.update()

    def set_target(self, x: float, y: float):
        self._target_pos = (x, y)
        self.update()

    def clear_markers(self):
        self._marker_pos = None
        self._target_pos = None
        self.update()

    def _world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        cx, cy = self.width() / 2, self.height() / 2
        sx = int(cx + (x - self._pan_x) * self._zoom)
        sy = int(cy - (y - self._pan_y) * self._zoom)
        return sx, sy

    def _screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        cx, cy = self.width() / 2, self.height() / 2
        x = (sx - cx) / self._zoom + self._pan_x
        y = -(sy - cy) / self._zoom + self._pan_y
        return x, y

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(20, 20, 30))

        # Draw grid
        painter.setPen(QPen(QColor(40, 40, 50), 1))
        for i in range(-50, 51, 5):
            sx1, sy1 = self._world_to_screen(i, -50)
            sx2, sy2 = self._world_to_screen(i, 50)
            painter.drawLine(sx1, sy1, sx2, sy2)
            sx1, sy1 = self._world_to_screen(-50, i)
            sx2, sy2 = self._world_to_screen(50, i)
            painter.drawLine(sx1, sy1, sx2, sy2)

        # Draw axes
        painter.setPen(QPen(QColor(100, 100, 100), 2))
        sx1, sy1 = self._world_to_screen(0, -50)
        sx2, sy2 = self._world_to_screen(0, 50)
        painter.drawLine(sx1, sy1, sx2, sy2)
        sx1, sy1 = self._world_to_screen(-50, 0)
        sx2, sy2 = self._world_to_screen(50, 0)
        painter.drawLine(sx1, sy1, sx2, sy2)

        # Draw points
        if self._points is not None and len(self._points) > 0:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(0, 150, 255, 180)))
            for pt in self._points:
                sx, sy = self._world_to_screen(pt[0], pt[1])
                if 0 <= sx < self.width() and 0 <= sy < self.height():
                    painter.drawEllipse(sx - 1, sy - 1, 3, 3)

        # Draw ego vehicle
        sx, sy = self._world_to_screen(0, 0)
        painter.setBrush(QBrush(QColor(0, 255, 0)))
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.drawEllipse(sx - 8, sy - 8, 16, 16)

        # Draw current marker (red)
        if self._marker_pos:
            sx, sy = self._world_to_screen(self._marker_pos[0], self._marker_pos[1])
            painter.setBrush(QBrush(QColor(255, 0, 0)))
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawEllipse(sx - 10, sy - 10, 20, 20)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(sx + 15, sy + 5, "Current")

        # Draw target marker (green)
        if self._target_pos:
            sx, sy = self._world_to_screen(self._target_pos[0], self._target_pos[1])
            painter.setBrush(QBrush(QColor(0, 255, 0)))
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawEllipse(sx - 10, sy - 10, 20, 20)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(sx + 15, sy + 5, "Target")

        # Status and instructions
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(10, 20, self._status_text)
        painter.drawText(10, 40, "Click to set correct position | Scroll to zoom")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            x, y = self._screen_to_world(int(event.position().x()), int(event.position().y()))
            self._target_pos = (x, y)
            self.update()
            self.position_clicked.emit(x, y)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta > 0:
            self._zoom *= 1.2
        else:
            self._zoom /= 1.2
        self._zoom = max(1, min(50, self._zoom))
        self.update()


class CalibrationDialog(QDialog):
    """Dialog for manual calibration."""

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.setWindowTitle("Camera-LiDAR Calibration Tool")
        self.setMinimumSize(1000, 700)

        self.calibration_points: List[CalibrationPoint] = []
        self.current_detection = None
        self.calculated_angles = {}

        self._setup_ui()
        self._connect_signals()

        # Auto-load current frame on open
        self._load_current_frame()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        # Instructions
        instr_label = QLabel(
            "<b>Instructions:</b> 1) In main app, press Y to run YOLO detection | "
            "2) Load frame here | 3) Select a detection | 4) Click LiDAR view where object should be | "
            "5) Add point | 6) Apply calibration"
        )
        instr_label.setWordWrap(True)
        instr_label.setStyleSheet("background-color: #2a2a3a; padding: 8px; border-radius: 4px;")
        layout.addWidget(instr_label)

        # Top controls
        controls = QHBoxLayout()

        # Frame selector
        frame_group = QGroupBox("Frame Selection")
        frame_layout = QHBoxLayout(frame_group)
        frame_layout.addWidget(QLabel("Frame:"))
        self.frame_spin = QSpinBox()
        self.frame_spin.setRange(0, 999)
        frame_layout.addWidget(self.frame_spin)
        self.load_btn = QPushButton("Load Frame")
        frame_layout.addWidget(self.load_btn)
        controls.addWidget(frame_group)

        # Camera selector
        cam_group = QGroupBox("Camera")
        cam_layout = QHBoxLayout(cam_group)
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["0: Front-Left", "1: Front-Right", "2: Back-Left", "3: Back-Right"])
        cam_layout.addWidget(self.camera_combo)
        controls.addWidget(cam_group)

        # Detection selector
        det_group = QGroupBox("Detection")
        det_layout = QHBoxLayout(det_group)
        self.detection_combo = QComboBox()
        det_layout.addWidget(self.detection_combo)
        self.select_det_btn = QPushButton("Select")
        det_layout.addWidget(self.select_det_btn)
        controls.addWidget(det_group)

        # Status label
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #aaa;")
        controls.addWidget(self.status_label)

        controls.addStretch()
        layout.addLayout(controls)

        # Main view area
        splitter = QSplitter(Qt.Horizontal)

        # LiDAR calibration view
        lidar_group = QGroupBox("LiDAR View - Click to set correct position")
        lidar_layout = QVBoxLayout(lidar_group)
        self.lidar_view = LidarCalibView()
        lidar_layout.addWidget(self.lidar_view)
        splitter.addWidget(lidar_group)

        # Calibration points list
        points_group = QGroupBox("Calibration Points")
        points_layout = QVBoxLayout(points_group)
        self.points_list = QListWidget()
        points_layout.addWidget(self.points_list)

        btn_layout = QHBoxLayout()
        self.add_point_btn = QPushButton("Add Point")
        self.add_point_btn.setEnabled(False)
        self.remove_point_btn = QPushButton("Remove")
        self.clear_points_btn = QPushButton("Clear All")
        btn_layout.addWidget(self.add_point_btn)
        btn_layout.addWidget(self.remove_point_btn)
        btn_layout.addWidget(self.clear_points_btn)
        points_layout.addLayout(btn_layout)

        splitter.addWidget(points_group)
        splitter.setSizes([700, 300])
        layout.addWidget(splitter)

        # Results area
        results_group = QGroupBox("Calculated Parameters")
        results_layout = QHBoxLayout(results_group)
        self.results_label = QLabel("Add calibration points to calculate parameters...")
        results_layout.addWidget(self.results_label)
        self.apply_btn = QPushButton("Apply Calibration")
        self.apply_btn.setEnabled(False)
        results_layout.addWidget(self.apply_btn)
        layout.addWidget(results_group)

        # Bottom buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.close_btn = QPushButton("Close")
        btn_row.addWidget(self.close_btn)
        layout.addLayout(btn_row)

    def _connect_signals(self):
        self.load_btn.clicked.connect(self._load_frame)
        self.select_det_btn.clicked.connect(self._select_detection)
        self.lidar_view.position_clicked.connect(self._on_lidar_clicked)
        self.add_point_btn.clicked.connect(self._add_calibration_point)
        self.remove_point_btn.clicked.connect(self._remove_point)
        self.clear_points_btn.clicked.connect(self._clear_points)
        self.apply_btn.clicked.connect(self._apply_calibration)
        self.close_btn.clicked.connect(self.close)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)

    def _load_current_frame(self):
        """Load current frame data on dialog open."""
        if self.app.project:
            self.frame_spin.setValue(self.app.project.current_frame_idx)
            self._load_frame()

    def _load_frame(self):
        frame_num = self.frame_spin.value()
        if not self.app.project:
            self.status_label.setText("No project loaded!")
            return

        self.status_label.setText(f"Loading frame {frame_num}...")
        self.app.go_to_frame(frame_num)

        # Load LiDAR points
        from ..core.io.pcd_loader import load_pcd
        lidar_path = self.app.project.get_lidar_path()

        if lidar_path and lidar_path.exists():
            points, colors, metadata = load_pcd(str(lidar_path))
            if points is not None and len(points) > 0:
                self.lidar_view.set_points(points[:, :2])
                self.status_label.setText(f"Frame {frame_num}: {len(points)} LiDAR points")
            else:
                self.lidar_view._status_text = "No LiDAR points found"
                self.lidar_view.update()
                self.status_label.setText(f"Frame {frame_num}: No LiDAR points!")
        else:
            self.lidar_view._status_text = f"LiDAR file not found"
            self.lidar_view.update()
            self.status_label.setText(f"Frame {frame_num}: LiDAR file not found!")

        self._update_detections()

    def _update_detections(self):
        self.detection_combo.clear()
        det_count = 0
        cam_names = {0: "FL", 1: "FR", 2: "BL", 3: "BR"}
        if self.app.current_annotation:
            for obj in self.app.current_annotation.objects:
                # Find which cameras have this detection
                cams_with_det = []
                for cam_key, box in obj.box_2d.items():
                    if box.visible:
                        cams_with_det.append(cam_names.get(int(cam_key), cam_key))

                if cams_with_det:
                    cam_str = ",".join(cams_with_det)
                    name = f"T{obj.track_id}" if obj.track_id else obj.object_id[:6]
                    label = f"[{cam_str}] {name}: {obj.class_name}"
                    self.detection_combo.addItem(label, obj.object_id)
                    det_count += 1

        if det_count == 0:
            self.detection_combo.addItem("(No detections - press Y in main app)")

    def _on_camera_changed(self, index):
        self._update_detections()

    def _select_detection(self):
        if self.detection_combo.count() == 0:
            return

        obj_id = self.detection_combo.currentData()
        if not obj_id or not self.app.current_annotation:
            QMessageBox.warning(self, "No Detection",
                "No detection selected.\n\nFirst run YOLO detection (Y) in the main window.")
            return

        for obj in self.app.current_annotation.objects:
            if obj.object_id == obj_id:
                # Find the first camera with this detection
                cam_id = None
                for cam_key, box in obj.box_2d.items():
                    if box.visible:
                        cam_id = int(cam_key)
                        break

                if cam_id is None:
                    self.status_label.setText("No 2D box found for this detection")
                    return

                # Block signals to prevent interference
                self.camera_combo.blockSignals(True)
                self.camera_combo.setCurrentIndex(cam_id)
                self.camera_combo.blockSignals(False)

                bbox = obj.box_2d[str(cam_id)].bbox
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2

                # Get 3D center from box_3d
                center_3d = obj.box_3d.center if obj.box_3d is not None else None

                self.current_detection = {
                    "object_id": obj_id,
                    "camera_id": cam_id,
                    "bbox_center": (cx, cy),
                    "class_name": obj.class_name,
                    "current_3d": (center_3d[0], center_3d[1]) if center_3d is not None else (0, 0)
                }

                cam_names = {0: "Front-Left", 1: "Front-Right", 2: "Back-Left", 3: "Back-Right"}
                if center_3d is not None:
                    self.lidar_view.set_marker(center_3d[0], center_3d[1])
                    self.status_label.setText(f"Selected: {obj.class_name} from {cam_names.get(cam_id, cam_id)} at ({center_3d[0]:.1f}, {center_3d[1]:.1f}) - NOW CLICK on LiDAR view!")
                else:
                    self.status_label.setText(f"Selected: {obj.class_name} from {cam_names.get(cam_id, cam_id)} - NOW CLICK on LiDAR view where it should be!")

                self.lidar_view._target_pos = None
                self.lidar_view.update()
                self.add_point_btn.setEnabled(False)
                break

    def _on_lidar_clicked(self, x: float, y: float):
        if self.current_detection:
            self.lidar_view.set_target(x, y)
            self.current_detection["target_pos"] = (x, y)
            self.add_point_btn.setEnabled(True)
            self.status_label.setText(f"Target set at ({x:.1f}, {y:.1f}) - click Add Point")
        else:
            self.status_label.setText("First click 'Select' to choose a detection!")

    def _add_calibration_point(self):
        if not self.current_detection or "target_pos" not in self.current_detection:
            return

        point = CalibrationPoint(
            camera_id=self.current_detection["camera_id"],
            bbox_center=self.current_detection["bbox_center"],
            lidar_pos=self.current_detection["target_pos"],
            class_name=self.current_detection["class_name"],
            current_3d=self.current_detection["current_3d"]
        )
        self.calibration_points.append(point)

        item_text = f"Cam {point.camera_id}: ({point.current_3d[0]:.1f}, {point.current_3d[1]:.1f}) -> ({point.lidar_pos[0]:.1f}, {point.lidar_pos[1]:.1f})"
        self.points_list.addItem(item_text)

        self.current_detection = None
        self.lidar_view.clear_markers()
        self.add_point_btn.setEnabled(False)
        self.status_label.setText(f"Added point. Total: {len(self.calibration_points)}")

        if len(self.calibration_points) >= 1:
            self._calculate_calibration()

    def _remove_point(self):
        row = self.points_list.currentRow()
        if row >= 0:
            self.points_list.takeItem(row)
            del self.calibration_points[row]
            if len(self.calibration_points) >= 1:
                self._calculate_calibration()
            else:
                self.results_label.setText("Add calibration points...")
                self.apply_btn.setEnabled(False)

    def _clear_points(self):
        self.points_list.clear()
        self.calibration_points.clear()
        self.results_label.setText("Add calibration points to calculate parameters...")
        self.apply_btn.setEnabled(False)
        self.lidar_view.clear_markers()
        self.status_label.setText("Cleared all points")

    def _calculate_calibration(self):
        """Calculate calibration based on adjustment from current to target position."""
        if len(self.calibration_points) < 1:
            return

        from ..core.calibration import get_calibration_manager
        calib = get_calibration_manager()

        cam_points = {}
        for pt in self.calibration_points:
            if pt.camera_id not in cam_points:
                cam_points[pt.camera_id] = []
            cam_points[pt.camera_id].append(pt)

        results = []
        self.calculated_angles = {}
        self.calculated_depth_scales = {}

        for cam_id, points in cam_points.items():
            angle_adjustments = []
            depth_scales = []

            for pt in points:
                curr_x, curr_y = pt.current_3d
                tx, ty = pt.lidar_pos

                # Calculate angle for current position (after 90 CCW rotation)
                # In LiDAR coords: x = -y_raw, y = x_raw
                # Reverse: y_raw = -x, x_raw = y
                # angle = arctan2(y_raw, x_raw) = arctan2(-x, y)
                current_angle_rad = np.arctan2(-curr_x, curr_y)
                current_angle_deg = np.degrees(current_angle_rad)

                # Calculate angle for target position
                target_angle_rad = np.arctan2(-tx, ty)
                target_angle_deg = np.degrees(target_angle_rad)

                # The angle adjustment needed
                adjustment = target_angle_deg - current_angle_deg
                angle_adjustments.append(adjustment)

                # Calculate depth (distance from origin)
                current_depth = np.sqrt(curr_x**2 + curr_y**2)
                target_depth = np.sqrt(tx**2 + ty**2)

                # Depth scale factor: if current is 10m but should be 15m, scale = 1.5
                if current_depth > 0.1:  # Avoid division by zero
                    scale = target_depth / current_depth
                    depth_scales.append(scale)

            # Calculate angle adjustment
            avg_angle_adjustment = np.mean(angle_adjustments)
            current_base = calib.CAMERA_ANGLES.get(cam_id, 0)
            new_angle = current_base + avg_angle_adjustment
            self.calculated_angles[cam_id] = new_angle

            # Calculate depth scale
            if depth_scales:
                avg_depth_scale = np.mean(depth_scales)
                current_depth_scale = calib.DEPTH_SCALES.get(cam_id, 1.0)
                # Compound the scale: if current scale is 1.2 and we need 1.5x more, new scale = 1.2 * 1.5 = 1.8
                new_depth_scale = current_depth_scale * avg_depth_scale
                self.calculated_depth_scales[cam_id] = new_depth_scale
                results.append(f"Cam {cam_id}: angle {current_base:.1f}->{new_angle:.1f} | depth x{new_depth_scale:.2f}")
            else:
                results.append(f"Cam {cam_id}: angle {current_base:.1f}->{new_angle:.1f}")

        self.results_label.setText("  |  ".join(results))
        self.apply_btn.setEnabled(True)

    def _apply_calibration(self):
        if not self.calculated_angles and not getattr(self, 'calculated_depth_scales', {}):
            return

        from ..core.calibration import get_calibration_manager
        calib = get_calibration_manager()

        msg = "Applied calibration:\n"

        # Apply angle calibrations
        for cam_id, angle in self.calculated_angles.items():
            calib.CAMERA_ANGLES[cam_id] = angle
            msg += f"  Camera {cam_id}: angle = {angle:.1f} deg\n"

        # Apply depth scale calibrations
        if hasattr(self, 'calculated_depth_scales'):
            for cam_id, scale in self.calculated_depth_scales.items():
                calib.DEPTH_SCALES[cam_id] = scale
                msg += f"  Camera {cam_id}: depth scale = {scale:.2f}x\n"

        msg += "\nClose this dialog and rerun YOLO detection (Y) to see results."

        QMessageBox.information(self, "Calibration Applied", msg)
        self.status_label.setText("Calibration applied! Close and rerun detection.")


def show_calibration_dialog(app, parent=None):
    dialog = CalibrationDialog(app, parent)
    dialog.exec()
