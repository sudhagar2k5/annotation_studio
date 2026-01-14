"""Main window for Annotation Studio."""

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QMenuBar, QMenu, QToolBar, QStatusBar, QFileDialog, QMessageBox,
    QLabel, QSpinBox, QPushButton, QFrame, QApplication, QTabWidget
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QIcon

from typing import Optional
from ..app import AnnotationStudio
from .lidar_viewer import LidarViewer
from .lidar_3d_viewer import Lidar3DViewer
from .camera_viewer import CameraPanel
from .object_list import ObjectListPanel
from .properties_panel import PropertiesPanel
from ..core.calibration import get_calibration_manager



def estimate_3d_from_2d(bbox, cam_id, class_name, image_width=1600, image_height=900, lidar_points=None):
    """Estimate 3D box position from 2D detection using camera calibration."""
    calib_mgr = get_calibration_manager()
    center, dims = calib_mgr.estimate_3d_from_2d_bbox(
        bbox, cam_id, class_name, 
        lidar_points=lidar_points,
        image_size=(image_width, image_height)
    )
    return center, dims


def _old_estimate_3d_from_2d(bbox, cam_id, class_name, image_width=1600, image_height=900):
    """Estimate 3D box position from 2D detection.
    
    Args:
        bbox: [x1, y1, x2, y2] in image coordinates
        cam_id: Camera ID (0=Front-Left, 1=Front-Right, 2=Rear-Left, 3=Rear-Right)
        class_name: Object class for size estimation
        image_width, image_height: Image dimensions
    
    Returns:
        (center, dimensions) - 3D box center and dimensions
    """
    import numpy as np
    
    # 2D box center and size
    cx_2d = (bbox[0] + bbox[2]) / 2
    cy_2d = (bbox[1] + bbox[3]) / 2
    box_width = bbox[2] - bbox[0]
    box_height = bbox[3] - bbox[1]
    
    # Normalize to [-1, 1] range
    nx = (cx_2d - image_width / 2) / (image_width / 2)  # -1 left, +1 right
    ny = (cy_2d - image_height / 2) / (image_height / 2)  # -1 top, +1 bottom
    
    # Estimate distance based on box size (larger = closer)
    # Assume typical pedestrian is ~100px at 10m, ~200px at 5m
    box_size = max(box_width, box_height)
    if box_size > 10:
        distance = 1500 / box_size  # rough estimate
        distance = max(3, min(30, distance))  # clamp to 3-30m
    else:
        distance = 15  # default
    
    # Camera-specific direction vectors (approximate)
    # nuScenes: X forward, Y left, Z up
    cam_directions = {
        0: (1.0, 0.3, 0),    # Front-Left: forward, slightly left
        1: (1.0, -0.3, 0),   # Front-Right: forward, slightly right
        2: (-1.0, 0.3, 0),   # Rear-Left: backward, slightly left
        3: (-1.0, -0.3, 0),  # Rear-Right: backward, slightly right
    }
    
    dir_x, dir_y, dir_z = cam_directions.get(cam_id, (1, 0, 0))
    
    # Calculate 3D position
    x = dir_x * distance
    y = dir_y * distance - nx * distance * 0.5  # lateral offset from image position
    z = 0.0 - ny * 0.5  # height offset (objects lower in image are usually on ground)
    
    # Class-specific dimensions (length, width, height)
    class_dims = {
        "pedestrian": (0.6, 0.6, 1.7),
        "person_sitting": (0.6, 0.6, 1.2),
        "cyclist": (1.8, 0.6, 1.7),
        "bicycle": (1.8, 0.5, 1.0),
        "dog": (0.8, 0.4, 0.6),
        "car": (4.5, 1.8, 1.5),
        "truck": (6.0, 2.5, 2.5),
        "bus": (10.0, 2.5, 3.0),
        "motorcycle": (2.0, 0.8, 1.5),
        "cart": (1.0, 0.6, 1.0),
        "stroller": (1.0, 0.6, 1.0),
        "bollard": (0.3, 0.3, 1.0),
    }
    
    dims = class_dims.get(class_name, (1.0, 1.0, 1.7))
    
    return np.array([x, y, z]), np.array(dims)



def estimate_occlusion(bbox, all_boxes, image_width=1600, image_height=900, confidence=1.0):
    """Estimate occlusion level for a detection (continuous 0-1 range).

    Occlusion measures how much of an object is hidden/exiting FOV:
    - 0.0 = fully visible (completely in field of view)
    - 1.0 = fully occluded or exited (completely hidden or outside FOV)

    Args:
        bbox: [x1, y1, x2, y2] of this detection
        all_boxes: List of all other bboxes in this camera
        image_width, image_height: Image dimensions
        confidence: Detection confidence (0-1)

    Returns:
        occlusion: 0.0-1.0 continuous occlusion value
        truncation: 0.0-1.0 how much is outside image (entering/exiting FOV)
    """
    x1, y1, x2, y2 = bbox
    box_width = max(x2 - x1, 1)
    box_height = max(y2 - y1, 1)
    box_area = box_width * box_height

    # Calculate truncation (how much is at image boundary - entering/exiting FOV)
    truncation = 0.0
    margin = 10  # pixels from edge to consider truncated

    # Check each edge for truncation
    if x1 < margin:  # left edge - exiting left
        truncation += min(1.0, (margin - x1) / box_width)
    if y1 < margin:  # top edge - exiting top
        truncation += min(1.0, (margin - y1) / box_height)
    if x2 > image_width - margin:  # right edge - exiting right
        truncation += min(1.0, (x2 - (image_width - margin)) / box_width)
    if y2 > image_height - margin:  # bottom edge - exiting bottom
        truncation += min(1.0, (y2 - (image_height - margin)) / box_height)

    truncation = min(1.0, truncation)

    # Calculate occlusion from overlap with other boxes (object blocking this one)
    max_overlap = 0.0

    for other_bbox in all_boxes:
        if other_bbox == bbox:
            continue
        ox1, oy1, ox2, oy2 = other_bbox

        # Calculate intersection
        ix1 = max(x1, ox1)
        iy1 = max(y1, oy1)
        ix2 = min(x2, ox2)
        iy2 = min(y2, oy2)

        if ix1 < ix2 and iy1 < iy2:
            intersection = (ix2 - ix1) * (iy2 - iy1)
            overlap_ratio = intersection / box_area
            max_overlap = max(max_overlap, overlap_ratio)

    # Combine factors for final occlusion score (0-1 continuous)
    # Truncation: object entering/exiting FOV
    # Overlap: object blocked by another object  
    # Confidence: low confidence suggests occlusion
    conf_factor = (1.0 - confidence) * 0.3  # low confidence contributes up to 0.3

    # Final occlusion is the max of all factors
    occlusion = min(1.0, max(truncation, max_overlap, conf_factor))

    return occlusion, truncation




def update_all_occlusions(annotation, camera_detections, image_width=1600, image_height=900):
    """Update occlusion values for all objects based on current frame detections.
    
    This should be called after tracking to update occlusion as objects move.
    """
    if not annotation:
        return
    
    for obj in annotation.objects:
        # Check each camera where this object has a 2D box
        max_occlusion = 0
        max_truncation = 0.0
        
        for cam_key, box_2d in obj.box_2d.items():
            if box_2d.bbox is None or not box_2d.visible:
                continue
            
            bbox = box_2d.bbox
            if hasattr(bbox, 'tolist'):
                bbox = bbox.tolist()
            
            # Get other boxes in this camera
            cam_id = int(cam_key)
            other_boxes = []
            for other_obj in annotation.objects:
                if other_obj.object_id == obj.object_id:
                    continue
                if cam_key in other_obj.box_2d and other_obj.box_2d[cam_key].bbox is not None:
                    other_bbox = other_obj.box_2d[cam_key].bbox
                    if hasattr(other_bbox, 'tolist'):
                        other_bbox = other_bbox.tolist()
                    other_boxes.append(other_bbox)
            
            # Calculate occlusion for this camera view
            occlusion, truncation = estimate_occlusion(bbox, other_boxes, image_width, image_height)
            
            max_occlusion = max(max_occlusion, occlusion)
            max_truncation = max(max_truncation, truncation)
        
        # Update object's occlusion values
        obj.occlusion = max_occlusion
        obj.truncation = max_truncation


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self, app: AnnotationStudio):
        super().__init__()

        self.app = app
        self._setup_ui()
        self._setup_menus()
        self._setup_toolbar()
        self._setup_statusbar()
        self._connect_signals()

        # Auto-save timer
        self._auto_save_timer = QTimer(self)
        self._auto_save_timer.timeout.connect(self._auto_save)
        if self.app.config.auto_save:
            self._auto_save_timer.start(self.app.config.auto_save_interval * 1000)

    def _setup_ui(self):
        """Setup the main UI layout."""
        self.setWindowTitle("Annotation Studio")
        self.setMinimumSize(1200, 800)

        # Restore window size
        config = self.app.config
        self.resize(config.window_width, config.window_height)
        if config.window_maximized:
            self.showMaximized()

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # Main splitter (horizontal)
        main_splitter = QSplitter(Qt.Horizontal)

        # Left side: LiDAR viewers in tabs (2D BEV + 3D OpenGL)
        self.lidar_tab_widget = QTabWidget()
        self.lidar_viewer = LidarViewer(self.app)
        self.lidar_3d_viewer = Lidar3DViewer(self.app)
        self.lidar_tab_widget.addTab(self.lidar_viewer, "2D BEV")
        self.lidar_tab_widget.addTab(self.lidar_3d_viewer, "3D View")

        # Right side: Camera views + panels
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        # Camera panel (2x2 grid)
        self.camera_panel = CameraPanel(self.app)

        # Bottom splitter for object list and properties
        bottom_splitter = QSplitter(Qt.Horizontal)

        self.object_list = ObjectListPanel(self.app)
        self.properties_panel = PropertiesPanel(self.app)

        bottom_splitter.addWidget(self.object_list)
        bottom_splitter.addWidget(self.properties_panel)
        bottom_splitter.setSizes([300, 300])

        right_layout.addWidget(self.camera_panel, stretch=2)
        right_layout.addWidget(bottom_splitter, stretch=1)

        main_splitter.addWidget(self.lidar_tab_widget)
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([600, 600])

        main_layout.addWidget(main_splitter)

    def _setup_menus(self):
        """Setup menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        self.action_new = QAction("&New Project...", self)
        self.action_new.setShortcut(QKeySequence.New)
        self.action_new.triggered.connect(self._on_new_project)
        file_menu.addAction(self.action_new)

        self.action_open = QAction("&Open Project...", self)
        self.action_open.setShortcut(QKeySequence.Open)
        self.action_open.triggered.connect(self._on_open_project)
        file_menu.addAction(self.action_open)

        self.recent_menu = file_menu.addMenu("Recent Projects")
        self._update_recent_menu()

        file_menu.addSeparator()

        self.action_save = QAction("&Save", self)
        self.action_save.setShortcut(QKeySequence.Save)
        self.action_save.triggered.connect(self._on_save)
        file_menu.addAction(self.action_save)

        file_menu.addSeparator()

        self.action_export = QAction("&Export...", self)
        self.action_export.triggered.connect(self._on_export)
        file_menu.addAction(self.action_export)

        file_menu.addSeparator()

        self.action_exit = QAction("E&xit", self)
        self.action_exit.setShortcut(QKeySequence.Quit)
        self.action_exit.triggered.connect(self.close)
        file_menu.addAction(self.action_exit)

        # Edit menu
        edit_menu = menubar.addMenu("&Edit")

        self.action_undo = QAction("&Undo", self)
        self.action_undo.setShortcut(QKeySequence.Undo)
        self.action_undo.triggered.connect(self._on_undo)
        edit_menu.addAction(self.action_undo)

        self.action_redo = QAction("&Redo", self)
        self.action_redo.setShortcut(QKeySequence.Redo)
        self.action_redo.triggered.connect(self._on_redo)
        edit_menu.addAction(self.action_redo)

        edit_menu.addSeparator()

        self.action_delete = QAction("&Delete Selected", self)
        self.action_delete.setShortcut(QKeySequence.Delete)
        self.action_delete.triggered.connect(self._on_delete)
        edit_menu.addAction(self.action_delete)

        # View menu
        view_menu = menubar.addMenu("&View")

        self.action_toggle_bev = QAction("Toggle &BEV Mode", self)
        self.action_toggle_bev.setShortcut("B")
        self.action_toggle_bev.triggered.connect(self._on_toggle_bev)
        view_menu.addAction(self.action_toggle_bev)

        self.action_toggle_grid = QAction("Toggle &Grid", self)
        self.action_toggle_grid.setShortcut("G")
        self.action_toggle_grid.triggered.connect(self._on_toggle_grid)
        view_menu.addAction(self.action_toggle_grid)

        self.action_toggle_annotations = QAction("Toggle &Annotations", self)
        self.action_toggle_annotations.setShortcut("H")
        self.action_toggle_annotations.triggered.connect(self._on_toggle_annotations)
        view_menu.addAction(self.action_toggle_annotations)

        # Tools menu
        tools_menu = menubar.addMenu("&Tools")

        self.action_new_box = QAction("&New Box", self)
        self.action_new_box.setShortcut("N")
        self.action_new_box.triggered.connect(self._on_new_box)
        tools_menu.addAction(self.action_new_box)

        tools_menu.addSeparator()

        self.action_copy_next = QAction("&Copy to Next Frame", self)
        self.action_copy_next.setShortcut("C")
        self.action_copy_next.triggered.connect(self._on_copy_next)
        tools_menu.addAction(self.action_copy_next)

        self.action_interpolate = QAction("&Interpolate Track", self)
        self.action_interpolate.setShortcut("I")
        self.action_interpolate.triggered.connect(self._on_interpolate)
        tools_menu.addAction(self.action_interpolate)

        tools_menu.addSeparator()

        self.action_run_detection = QAction("&Run Detection (YOLO)", self)
        self.action_run_detection.setShortcut("Y")
        self.action_run_detection.triggered.connect(self._on_run_detection)
        tools_menu.addAction(self.action_run_detection)

        self.action_load_model = QAction("&Load Detection Model...", self)
        self.action_load_model.triggered.connect(self._on_load_model)
        tools_menu.addAction(self.action_load_model)

        tools_menu.addSeparator()

        self.action_calibration = QAction("Camera-LiDAR &Calibration...", self)
        self.action_calibration.setShortcut("Ctrl+K")
        self.action_calibration.triggered.connect(self._on_calibration)
        tools_menu.addAction(self.action_calibration)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        self.action_shortcuts = QAction("&Keyboard Shortcuts", self)
        self.action_shortcuts.triggered.connect(self._on_show_shortcuts)
        help_menu.addAction(self.action_shortcuts)

        self.action_about = QAction("&About", self)
        self.action_about.triggered.connect(self._on_about)
        help_menu.addAction(self.action_about)

    def _setup_toolbar(self):
        """Setup main toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        # Project buttons
        toolbar.addAction(self.action_open)
        toolbar.addAction(self.action_save)
        toolbar.addSeparator()

        # Edit buttons
        toolbar.addAction(self.action_undo)
        toolbar.addAction(self.action_redo)
        toolbar.addSeparator()

        # Frame navigation
        toolbar.addWidget(QLabel("Frame:"))

        self.btn_prev_frame = QPushButton("<")
        self.btn_prev_frame.setFixedWidth(30)
        self.btn_prev_frame.clicked.connect(self._on_prev_frame)
        toolbar.addWidget(self.btn_prev_frame)

        self.frame_spinbox = QSpinBox()
        self.frame_spinbox.setMinimum(0)
        self.frame_spinbox.setMaximum(0)
        self.frame_spinbox.valueChanged.connect(self._on_frame_changed)
        toolbar.addWidget(self.frame_spinbox)

        self.frame_count_label = QLabel("/ 0")
        toolbar.addWidget(self.frame_count_label)

        self.btn_next_frame = QPushButton(">")
        self.btn_next_frame.setFixedWidth(30)
        self.btn_next_frame.clicked.connect(self._on_next_frame)
        toolbar.addWidget(self.btn_next_frame)

        toolbar.addSeparator()

        # Tool buttons
        self.btn_new_box = QPushButton("New Box (N)")
        self.btn_new_box.clicked.connect(self._on_new_box)
        toolbar.addWidget(self.btn_new_box)

        toolbar.addSeparator()

        # Detection button
        self.btn_detect = QPushButton("Detect (Y)")
        self.btn_detect.clicked.connect(self._on_run_detection)
        toolbar.addWidget(self.btn_detect)

    def _setup_statusbar(self):
        """Setup status bar."""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)

        self.status_frame = QLabel("No project")
        self.status_objects = QLabel("Objects: 0")
        self.status_modified = QLabel("")

        self.statusbar.addWidget(self.status_frame, stretch=1)
        self.statusbar.addPermanentWidget(self.status_objects)
        self.statusbar.addPermanentWidget(self.status_modified)

    def _connect_signals(self):
        """Connect application signals."""
        self.app.project_loaded.connect(self._on_project_loaded)
        self.app.project_closed.connect(self._on_project_closed)
        self.app.frame_changed.connect(self._on_frame_updated)
        self.app.annotation_changed.connect(self._on_annotation_updated)
        self.app.object_selected.connect(self._on_selection_changed)

    def _update_recent_menu(self):
        """Update recent projects menu."""
        self.recent_menu.clear()
        recent = self.app.config_manager.get_recent_projects()

        for path in recent:
            action = self.recent_menu.addAction(path)
            action.triggered.connect(lambda checked, p=path: self._open_recent(p))

        if not recent:
            self.recent_menu.addAction("(No recent projects)").setEnabled(False)

    def _open_recent(self, path: str):
        """Open a recent project."""
        self.app.open_project(path)

    # Menu actions
    def _on_new_project(self):
        """Create new project."""
        path = QFileDialog.getExistingDirectory(
            self, "Select Project Directory"
        )
        if path:
            self.app.create_project(path)

    def _on_open_project(self):
        """Open existing project."""
        path = QFileDialog.getExistingDirectory(
            self, "Open Project Directory"
        )
        if path:
            self.app.open_project(path)

    def _on_save(self):
        """Save project."""
        if self.app.save_project():
            self.statusbar.showMessage("Project saved", 3000)

    def _on_export(self):
        """Export annotations."""
        # TODO: Implement export dialog
        QMessageBox.information(self, "Export", "Export functionality coming soon")

    def _on_undo(self):
        """Undo action."""
        self.app.undo()

    def _on_redo(self):
        """Redo action."""
        self.app.redo()

    def _on_delete(self):
        """Delete selected object."""
        if self.app.selected_object:
            self.app.delete_object(self.app.selected_object.object_id)

    def _on_toggle_bev(self):
        """Toggle BEV mode."""
        self.lidar_viewer.toggle_bev()

    def _on_toggle_grid(self):
        """Toggle grid display."""
        self.lidar_viewer.toggle_grid()

    def _on_toggle_annotations(self):
        """Toggle annotation visibility."""
        self.lidar_viewer.toggle_annotations()
        self.camera_panel.toggle_annotations()

    def _on_new_box(self):
        """Start new box creation."""
        self.lidar_viewer.start_box_creation()

    def _on_copy_next(self):
        """Copy selected to next frame."""
        if self.app.selected_object:
            self.app.copy_to_next_frame(self.app.selected_object.object_id)

    def _on_interpolate(self):
        """Interpolate selected track."""
        if self.app.selected_object and self.app.selected_object.track_id:
            count = self.app.interpolate_track(self.app.selected_object.track_id)
            self.statusbar.showMessage(f"Interpolated {count} frames", 3000)

    def _on_run_detection(self):
        """Run YOLO detection on current frame."""
        if not self.app.has_project:
            QMessageBox.warning(self, "No Project", "Please open a project first.")
            return

        from ..core.inference import get_detector, get_tracker

        detector = get_detector()
        tracker = get_tracker()
        if not detector.is_loaded:
            self.statusbar.showMessage("Loading detection model...", 0)
            QApplication.processEvents()
            if not detector.load_model():
                QMessageBox.warning(
                    self, "Model Error",
                    "Could not load YOLO model.\n\n"
                    "Make sure you have trained a model at:\n"
                    "training/runs/detect/nuscenes_detector/weights/best.pt\n\n"
                    "Or use Tools > Load Detection Model to select a custom model."
                )
                self.statusbar.clearMessage()
                return

        self.statusbar.showMessage("Running detection...", 0)
        QApplication.processEvents()

        # Get camera image paths
        camera_paths = {}
        for i in range(4):
            path = self.app.project.get_camera_path(i)
            if path and path.exists():
                camera_paths[i] = str(path)

        # Run detection
        all_detections = detector.detect_all_cameras(camera_paths, conf_threshold=0.25)

        # Count total detections
        total = sum(len(d) for d in all_detections.values())

        if total == 0:
            self.statusbar.showMessage("No detections found", 3000)
            return

        # Add detections as annotations (2D boxes only for now)
        from ..core.annotation import ObjectAnnotation, Box2D, Box3D
        import uuid
        import numpy as np

        # Load LiDAR points for depth estimation
        lidar_points = None
        lidar_path = self.app.project.get_lidar_path()
        if lidar_path and lidar_path.exists():
            try:
                from ..core.io.pcd_loader import load_pcd
                lidar_points, _, _ = load_pcd(str(lidar_path))
            except Exception as e:
                print(f"Could not load LiDAR points: {e}")

        added = 0
        for cam_id, detections in all_detections.items():
            # Apply tracking for consistent IDs across frames
            tracked_dets = tracker.update(detections, camera_id=cam_id)
            
            # Collect all bboxes for occlusion calculation
            all_bboxes = [d["bbox"] for d in tracked_dets]
            
            for det in tracked_dets:
                # Create 2D box annotation
                bbox = det["bbox"]  # [x1, y1, x2, y2]
                track_id = det.get("track_id")
                
                # Estimate occlusion
                occlusion, truncation = estimate_occlusion(
                    bbox, all_bboxes, confidence=det.get("conf", 1.0)
                )

                # Estimate 3D position from 2D detection (using LiDAR points for depth)
                center_3d, dims_3d = estimate_3d_from_2d(bbox, cam_id, det["class"], lidar_points=lidar_points)
                dummy_box_3d = Box3D(
                    center=center_3d,
                    dimensions=dims_3d,
                    rotation=np.array([0.0, 0.0, 0.0])
                )

                # Create object with 2D detection
                obj = ObjectAnnotation(
                    object_id=str(uuid.uuid4()),
                    class_name=det["class"],
                    box_3d=dummy_box_3d,
                    annotator="yolo_auto"
                )
                obj.track_id = track_id
                obj.occlusion = occlusion
                obj.truncation = truncation  # Assign tracked ID

                # Set 2D box for this camera
                obj.box_2d[str(cam_id)] = Box2D(
                    bbox=bbox,
                    visible=True,
                    truncated=False,
                    projected_from_3d=False
                )

                # Add to current frame
                self.app.current_annotation.add_object(obj)
                added += 1

        # Update occlusion for all objects
        update_all_occlusions(self.app.current_annotation, all_detections)
        
        self.app.project.mark_modified()
        self.app.annotation_changed.emit(self.app.current_frame_id)

        # Update views
        self.camera_panel._on_annotation_changed(self.app.current_frame_id)

        self.statusbar.showMessage(f"Added {added} detections from {len(camera_paths)} cameras", 3000)

    def _on_calibration(self):
        """Open calibration dialog."""
        from .calibration_dialog import show_calibration_dialog
        show_calibration_dialog(self.app, self)

    def _on_load_model(self):
        """Load a custom detection model."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model",
            "",
            "PyTorch Models (*.pt);;All Files (*)"
        )
        if path:
            from ..core.inference import get_detector
            detector = get_detector()
            if detector.load_model(path):
                self.statusbar.showMessage(f"Model loaded: {path}", 3000)
            else:
                QMessageBox.warning(self, "Error", f"Failed to load model: {path}")

    def _auto_detect(self):
        """Auto-run detection on current frame with tracking."""
        if not self.app.has_project:
            return

        from ..core.inference import get_detector, get_tracker

        detector = get_detector()
        tracker = get_tracker()
        if not detector.is_loaded:
            self.statusbar.showMessage("Loading detection model...", 0)
            QApplication.processEvents()
            if not detector.load_model():
                self.statusbar.showMessage("No detection model found", 3000)
                return

        self.statusbar.showMessage("Auto-detecting...", 0)
        QApplication.processEvents()

        # Get camera image paths
        camera_paths = {}
        for i in range(4):
            path = self.app.project.get_camera_path(i)
            if path and path.exists():
                camera_paths[i] = str(path)

        # Run detection with lower threshold for more detections
        all_detections = detector.detect_all_cameras(camera_paths, conf_threshold=0.15)

        # Count total detections
        total = sum(len(d) for d in all_detections.values())

        if total == 0:
            self.statusbar.showMessage("No detections", 2000)
            return

        # Add detections as annotations
        from ..core.annotation import ObjectAnnotation, Box2D, Box3D
        import uuid
        import numpy as np

        # Load LiDAR points for depth estimation
        lidar_points = None
        lidar_path = self.app.project.get_lidar_path()
        if lidar_path and lidar_path.exists():
            try:
                from ..core.io.pcd_loader import load_pcd
                lidar_points, _, _ = load_pcd(str(lidar_path))
            except Exception as e:
                print(f"Could not load LiDAR points: {e}")

        added = 0
        for cam_id, detections in all_detections.items():
            # Apply tracking to get consistent IDs
            tracked_dets = tracker.update(detections, camera_id=cam_id)

            # Collect all bboxes for occlusion calculation
            all_bboxes = [d["bbox"] for d in tracked_dets]
            
            for det in tracked_dets:
                bbox = det["bbox"]
                track_id = det.get("track_id")
                
                # Estimate occlusion
                occlusion, truncation = estimate_occlusion(
                    bbox, all_bboxes, confidence=det.get("conf", 1.0)
                )

                # Estimate 3D position from 2D detection (using LiDAR points for depth)
                center_3d, dims_3d = estimate_3d_from_2d(bbox, cam_id, det["class"], lidar_points=lidar_points)
                dummy_box_3d = Box3D(
                    center=center_3d,
                    dimensions=dims_3d,
                    rotation=np.array([0.0, 0.0, 0.0])
                )

                obj = ObjectAnnotation(
                    object_id=str(uuid.uuid4()),
                    class_name=det["class"],
                    box_3d=dummy_box_3d,
                    annotator="yolo_auto"
                )
                obj.track_id = track_id
                obj.occlusion = occlusion
                obj.truncation = truncation

                obj.box_2d[str(cam_id)] = Box2D(
                    bbox=bbox,
                    visible=True,
                    truncated=False,
                    projected_from_3d=False
                )

                self.app.current_annotation.add_object(obj)
                added += 1

        # Update occlusion for all objects based on current positions
        update_all_occlusions(self.app.current_annotation, all_detections)
        
        self.app.project.mark_modified()
        self.app.annotation_changed.emit(self.app.current_frame_id)
        self.camera_panel._on_annotation_changed(self.app.current_frame_id)

        self.statusbar.showMessage(f"Auto-detected {added} objects", 2000)

    def _on_show_shortcuts(self):
        """Show keyboard shortcuts."""
        shortcuts = """
Keyboard Shortcuts:

Navigation:
  A / D       - Previous / Next frame
  Space       - Play/Pause

Annotation:
  N           - New bounding box
  Delete      - Delete selected
  C           - Copy to next frame
  I           - Interpolate track
  T           - Assign track ID
  Y           - Run YOLO detection
  1-9         - Quick class assignment

View:
  B           - Toggle BEV mode
  G           - Toggle grid
  H           - Hide/show annotations
  F           - Focus on selected

Edit:
  Ctrl+S      - Save
  Ctrl+Z      - Undo
  Ctrl+Y      - Redo

Box Editing:
  Arrow keys  - Move in XY
  Page Up/Dn  - Move in Z
  [ / ]       - Decrease/Increase length
  { / }       - Decrease/Increase width
  - / +       - Decrease/Increase height
  R + drag    - Rotate
"""
        QMessageBox.information(self, "Keyboard Shortcuts", shortcuts)

    def _on_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About Annotation Studio",
            "Multi-Sensor Annotation Studio v0.1.0\n\n"
            "A cross-platform annotation tool for wheelchair navigation\n"
            "perception system with 4 cameras + 1 LiDAR.\n\n"
            "Target classes: pedestrian, person_sitting, cyclist,\n"
            "bicycle, dog, cart, stroller, bench, signboard, bollard"
        )

    # Frame navigation
    def _on_prev_frame(self):
        """Go to previous frame."""
        self.app.prev_frame()

    def _on_next_frame(self):
        """Go to next frame."""
        self.app.next_frame()

    def _on_frame_changed(self, value):
        """Handle frame spinbox change."""
        self.app.go_to_frame(value)

    # Signal handlers
    def _on_project_loaded(self, path):
        """Handle project loaded."""
        self.setWindowTitle(f"Annotation Studio - {path}")

        if self.app.project:
            self.frame_spinbox.setMaximum(max(0, self.app.project.frame_count - 1))
            self.frame_count_label.setText(f"/ {self.app.project.frame_count}")

        self._update_recent_menu()
        self._update_status()

    def _on_project_closed(self):
        """Handle project closed."""
        self.setWindowTitle("Annotation Studio")
        self.frame_spinbox.setMaximum(0)
        self.frame_count_label.setText("/ 0")
        self._update_status()

    def _on_frame_updated(self, frame_id):
        """Handle frame change."""
        if self.app.project:
            self.frame_spinbox.blockSignals(True)
            self.frame_spinbox.setValue(self.app.project.current_frame_idx)
            self.frame_spinbox.blockSignals(False)

        self._update_status()

        # Auto-run detection if frame has no annotations
        if self.app.current_annotation and len(self.app.current_annotation.objects) == 0:
            QTimer.singleShot(100, self._auto_detect)

    def _on_annotation_updated(self, frame_id):
        """Handle annotation change."""
        self._update_status()

    def _on_selection_changed(self, object_id):
        """Handle selection change."""
        pass

    def _update_status(self):
        """Update status bar."""
        if self.app.has_project:
            frame_id = self.app.current_frame_id or "N/A"
            idx = self.app.project.current_frame_idx + 1
            total = self.app.project.frame_count
            self.status_frame.setText(f"Frame {idx}/{total} ({frame_id})")

            obj_count = len(self.app.current_annotation.objects) if self.app.current_annotation else 0
            self.status_objects.setText(f"Objects: {obj_count}")

            if self.app.project.is_modified:
                self.status_modified.setText("Modified")
            else:
                self.status_modified.setText("")
        else:
            self.status_frame.setText("No project")
            self.status_objects.setText("Objects: 0")
            self.status_modified.setText("")

    def _auto_save(self):
        """Auto-save if enabled and project modified."""
        if self.app.has_project and self.app.project.is_modified:
            self.app.save_project()

    def closeEvent(self, event):
        """Handle window close."""
        if self.app.has_project and self.app.project.is_modified:
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "Save changes before closing?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
            )

            if reply == QMessageBox.Save:
                self.app.save_project()
            elif reply == QMessageBox.Cancel:
                event.ignore()
                return

        # Save window state
        config = self.app.config
        config.window_maximized = self.isMaximized()
        if not config.window_maximized:
            config.window_width = self.width()
            config.window_height = self.height()
        self.app.config_manager.save(config)

        event.accept()

    def keyPressEvent(self, event):
        """Handle key press events."""
        key = event.key()
        modifiers = event.modifiers()

        # Frame navigation
        if key == Qt.Key_A and not modifiers:
            self.app.prev_frame()
        elif key == Qt.Key_D and not modifiers:
            self.app.next_frame()

        # Quick class assignment (1-9, 0)
        elif Qt.Key_1 <= key <= Qt.Key_9 and not modifiers:
            class_idx = key - Qt.Key_1
            if self.app.selected_object:
                from ..core.annotation import CLASSES
                if class_idx < len(CLASSES):
                    self.app.modify_object(
                        self.app.selected_object.object_id,
                        class_name=CLASSES[class_idx]
                    )
        elif key == Qt.Key_0 and not modifiers:
            if self.app.selected_object:
                from ..core.annotation import CLASSES
                if len(CLASSES) > 9:
                    self.app.modify_object(
                        self.app.selected_object.object_id,
                        class_name=CLASSES[9]
                    )

        else:
            super().keyPressEvent(event)
