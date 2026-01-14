"""LiDAR point cloud viewer widget."""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QMouseEvent, QWheelEvent

import numpy as np
from typing import Optional, Tuple, List
from ..app import AnnotationStudio
from ..core.annotation import Box3D, CLASSES
from ..utils.colors import get_class_color


class LidarViewer(QWidget):
    """Widget for displaying and annotating LiDAR point clouds."""

    box_created = Signal(object)  # Box3D
    box_selected = Signal(str)  # object_id

    def __init__(self, app: AnnotationStudio):
        super().__init__()

        self.app = app
        self._points: Optional[np.ndarray] = None
        self._colors: Optional[np.ndarray] = None

        # View settings
        self._bev_mode = True  # Bird's eye view
        self._show_grid = True
        self._show_annotations = True

        # Camera/view parameters
        self._zoom = 10.0  # pixels per meter
        self._pan_x = 0.0  # meters
        self._pan_y = 0.0  # meters
        self._rotation = 0.0  # radians (for 3D view)

        # Interaction state
        self._is_dragging = False
        self._drag_start = None
        self._drag_mode = None  # 'pan', 'rotate', 'box_create', 'box_move', 'box_resize'

        # Box creation state
        self._creating_box = False
        self._box_start = None
        self._box_end = None
        self._box_class = "pedestrian"

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """Setup the UI."""
        self.setMinimumSize(400, 400)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

        # Enable custom painting
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    def _connect_signals(self):
        """Connect signals."""
        self.app.frame_changed.connect(self._on_frame_changed)
        self.app.annotation_changed.connect(self._on_annotation_changed)
        self.app.object_selected.connect(self._on_selection_changed)

    def _on_frame_changed(self, frame_id):
        """Handle frame change."""
        self._load_point_cloud()
        self.update()

    def _on_annotation_changed(self, frame_id):
        """Handle annotation change."""
        self.update()

    def _on_selection_changed(self, object_id):
        """Handle selection change - center and zoom on selected object."""
        if object_id and self.app.selected_object:
            # Center view on selected object
            obj = self.app.selected_object
            if obj.box_3d and obj.box_3d.center is not None:
                center = obj.box_3d.center
                dims = obj.box_3d.dimensions
                
                # Pan to center on object (pan values are in world coordinates)
                self._pan_x = center[0]  # X forward
                self._pan_y = center[1]  # Y left
                
                # Zoom to fit object with padding
                # Calculate zoom level based on object size
                max_dim = max(dims[0], dims[1]) if dims is not None else 2.0
                target_size = 150  # pixels for object to occupy
                self._zoom = target_size / (max_dim + 5)  # +5 meters padding
                self._zoom = max(5, min(50, self._zoom))  # Clamp zoom level
        self.update()

    def _load_point_cloud(self):
        """Load point cloud for current frame."""
        self._points = None
        self._colors = None

        if not self.app.has_project:
            return

        lidar_path = self.app.project.get_lidar_path()
        if lidar_path and lidar_path.exists():
            try:
                from ..core.io.pcd_loader import load_pcd
                self._points, self._colors, _ = load_pcd(str(lidar_path))
            except Exception as e:
                print(f"Error loading point cloud: {e}")

    def toggle_bev(self):
        """Toggle BEV mode."""
        self._bev_mode = not self._bev_mode
        self.update()

    def toggle_grid(self):
        """Toggle grid display."""
        self._show_grid = not self._show_grid
        self.update()

    def toggle_annotations(self):
        """Toggle annotation visibility."""
        self._show_annotations = not self._show_annotations
        self.update()

    def start_box_creation(self, class_name: str = "pedestrian"):
        """Start creating a new box."""
        self._creating_box = True
        self._box_class = class_name
        self._box_start = None
        self._box_end = None
        self.setCursor(Qt.CrossCursor)

    def _cancel_box_creation(self):
        """Cancel box creation."""
        self._creating_box = False
        self._box_start = None
        self._box_end = None
        self.setCursor(Qt.ArrowCursor)
        self.update()

    def _finish_box_creation(self):
        """Finish creating box."""
        if self._box_start is None or self._box_end is None:
            self._cancel_box_creation()
            return

        # Calculate box parameters
        x1, y1 = self._box_start
        x2, y2 = self._box_end

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        center_z = 0.9  # Default height (half of standing person)

        length = abs(x2 - x1)
        width = abs(y2 - y1)
        height = 1.8  # Default height for person

        # Minimum size
        length = max(length, 0.3)
        width = max(width, 0.3)

        box_3d = Box3D(
            center=np.array([center_x, center_y, center_z]),
            dimensions=np.array([length, width, height]),
            rotation=np.array([0, 0, 0])
        )

        # Create annotation
        self.app.create_object(self._box_class, box_3d)

        self._cancel_box_creation()

    def _world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to screen coordinates.

        nuScenes: X=forward, Y=left, Z=up
        BEV view: forward=UP, left=LEFT (standard top-down view)

        Screen coordinates: origin top-left, X right, Y down
        """
        cx, cy = self.width() / 2, self.height() / 2
        # X forward -> screen up (negative screen Y direction)
        # Y left -> screen left (negative screen X direction)
        sx = int(cx - (y - self._pan_y) * self._zoom)  # Y left -> screen left
        sy = int(cy - (x - self._pan_x) * self._zoom)  # X forward -> screen up
        return sx, sy

    def _screen_to_world(self, sx: int, sy: int) -> Tuple[float, float]:
        """Convert screen coordinates to world coordinates."""
        cx, cy = self.width() / 2, self.height() / 2
        # Inverse of world_to_screen
        x = -(sy - cy) / self._zoom + self._pan_x  # screen up -> X forward
        y = -(sx - cx) / self._zoom + self._pan_y  # screen left -> Y left
        return x, y

    def paintEvent(self, event):
        """Paint the widget."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Background
        painter.fillRect(self.rect(), QColor(30, 30, 30))

        # Draw grid
        if self._show_grid:
            self._draw_grid(painter)

        # Draw point cloud
        if self._points is not None:
            self._draw_points(painter)

        # Draw annotations
        if self._show_annotations:
            self._draw_annotations(painter)

        # Draw box being created
        if self._creating_box and self._box_start and self._box_end:
            self._draw_creating_box(painter)

        # Draw info overlay
        self._draw_overlay(painter)

    def _draw_grid(self, painter: QPainter):
        """Draw reference grid."""
        pen = QPen(QColor(60, 60, 60))
        pen.setWidth(1)
        painter.setPen(pen)

        # Grid spacing
        grid_step = 1.0  # 1 meter

        # Calculate visible range in world coordinates
        # With our mapping: X (forward) -> screen Y, Y (left) -> screen X
        w, h = self.width(), self.height()
        # Top-left corner (0,0): forward-left in world
        x_fwd, y_left = self._screen_to_world(0, 0)
        # Bottom-right corner (w,h): backward-right in world
        x_back, y_right = self._screen_to_world(w, h)
        
        x_min, x_max = min(x_fwd, x_back), max(x_fwd, x_back)
        y_min, y_max = min(y_left, y_right), max(y_left, y_right)

        # Draw vertical lines (constant Y in world = constant X on screen)
        y = np.floor(y_min / grid_step) * grid_step
        while y <= y_max:
            sx, _ = self._world_to_screen(0, y)
            painter.drawLine(sx, 0, sx, h)
            y += grid_step

        # Draw horizontal lines (constant X in world = constant Y on screen)
        x = np.floor(x_min / grid_step) * grid_step
        while x <= x_max:
            _, sy = self._world_to_screen(x, 0)
            painter.drawLine(0, sy, w, sy)
            x += grid_step

        # Draw origin axes (thicker)
        pen.setColor(QColor(100, 100, 100))
        pen.setWidth(2)
        painter.setPen(pen)

        ox, oy = self._world_to_screen(0, 0)
        painter.drawLine(ox, 0, ox, h)  # Y=0 axis (vertical line on screen)
        painter.drawLine(0, oy, w, oy)  # X=0 axis (horizontal line on screen)

    def _draw_points(self, painter: QPainter):
        """Draw point cloud."""
        if self._points is None or len(self._points) == 0:
            return

        # Subsample for performance
        max_points = 50000
        if len(self._points) > max_points:
            indices = np.random.choice(len(self._points), max_points, replace=False)
            points = self._points[indices]
            colors = self._colors[indices] if self._colors is not None else None
        else:
            points = self._points
            colors = self._colors

        # Draw points - in BEV mode use X,Y; in "3D" mode use X,Z (side view)
        for i, (x, y, z) in enumerate(points):
            if self._bev_mode:
                # Bird's eye view: X forward, Y left
                sx, sy = self._world_to_screen(x, y)
            else:
                # Side view: X forward, Z up
                sx, sy = self._world_to_screen(x, z)

            # Skip if outside view
            if not (0 <= sx < self.width() and 0 <= sy < self.height()):
                continue

            # Color by height or intensity
            if colors is not None:
                c = colors[i]
                color = QColor(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255))
            else:
                # Color by height (z)
                t = np.clip((z + 2) / 4, 0, 1)  # Assume -2 to 2 meters
                color = QColor(
                    int(255 * t),
                    int(255 * (1 - abs(2 * t - 1))),
                    int(255 * (1 - t))
                )

            painter.setPen(color)
            painter.drawPoint(sx, sy)

    def _draw_annotations(self, painter: QPainter):
        """Draw annotation boxes."""
        if not self.app.current_annotation:
            return

        selected_id = self.app.selected_object.object_id if self.app.selected_object else None

        for obj in self.app.current_annotation.objects:
            self._draw_box(painter, obj, selected=obj.object_id == selected_id)

    def _draw_box(self, painter: QPainter, obj, selected: bool = False):
        """Draw a single box."""
        box = obj.box_3d
        color = get_class_color(obj.class_name)

        # Setup pen
        pen = QPen(QColor(*color))
        pen.setWidth(3 if selected else 2)
        if obj.occlusion >= 0.5:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)

        corners = box.get_corners()  # 8 corners

        if self._bev_mode:
            # Draw box in BEV (top-down) - use X,Y
            # Get bottom 4 corners (indices 0-3)
            bottom_corners = corners[:4]
            screen_corners = [self._world_to_screen(c[0], c[1]) for c in bottom_corners]
            center_screen = self._world_to_screen(box.center[0], box.center[1])
        else:
            # Draw box in Side view - use X,Z
            # Get front face corners (indices 0,1,4,5 for a typical box)
            side_corners = [corners[0], corners[1], corners[5], corners[4]]
            screen_corners = [self._world_to_screen(c[0], c[2]) for c in side_corners]
            center_screen = self._world_to_screen(box.center[0], box.center[2])

        # Draw polygon
        for i in range(4):
            p1 = screen_corners[i]
            p2 = screen_corners[(i + 1) % 4]
            painter.drawLine(p1[0], p1[1], p2[0], p2[1])

        if self._bev_mode:
            # Draw direction indicator (front face) - only in BEV
            front_mid = (
                (screen_corners[2][0] + screen_corners[3][0]) // 2,
                (screen_corners[2][1] + screen_corners[3][1]) // 2
            )
            painter.drawLine(center_screen[0], center_screen[1], front_mid[0], front_mid[1])

        # Draw label with ID (always visible)
        short_id = obj.object_id[:6] if obj.object_id else "?"
        if obj.track_id:
            label = f"T{obj.track_id} {obj.class_name}"
        else:
            label = f"#{short_id} {obj.class_name}"

        # Label background
        label_width = len(label) * 7 + 6
        painter.fillRect(center_screen[0] - 2, center_screen[1] - 14, label_width, 14, QColor(*color))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(center_screen[0] + 2, center_screen[1] - 3, label)

        # Draw corner handles if selected
        if selected:
            painter.setBrush(QBrush(QColor(255, 255, 0)))
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            for corner in screen_corners:
                painter.drawEllipse(corner[0] - 4, corner[1] - 4, 8, 8)

    def _draw_creating_box(self, painter: QPainter):
        """Draw the box being created."""
        x1, y1 = self._box_start
        x2, y2 = self._box_end

        s1 = self._world_to_screen(x1, y1)
        s2 = self._world_to_screen(x2, y2)

        pen = QPen(QColor(0, 255, 0))
        pen.setWidth(2)
        pen.setStyle(Qt.DashLine)
        painter.setPen(pen)

        # Draw rectangle
        painter.drawRect(
            min(s1[0], s2[0]), min(s1[1], s2[1]),
            abs(s2[0] - s1[0]), abs(s2[1] - s1[1])
        )

    def _draw_overlay(self, painter: QPainter):
        """Draw info overlay."""
        painter.setPen(QColor(200, 200, 200))

        info = []
        info.append(f"Zoom: {self._zoom:.1f}x")
        mode_name = "BEV (Top-Down)" if self._bev_mode else "Side View (X-Z)"
        info.append(f"View: {mode_name}")
        info.append("Press B to toggle view")

        if self._points is not None:
            info.append(f"Points: {len(self._points):,}")
        else:
            info.append("No point cloud loaded")

        if self._creating_box:
            info.append("Creating box... (click and drag)")

        y = 20
        for line in info:
            painter.drawText(10, y, line)
            y += 16

    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press."""
        pos = event.position()
        world_pos = self._screen_to_world(int(pos.x()), int(pos.y()))

        if event.button() == Qt.LeftButton:
            if self._creating_box:
                self._box_start = world_pos
                self._box_end = world_pos
            else:
                # Check for object selection
                clicked_obj = self._hit_test(world_pos)
                if clicked_obj:
                    self.app.select_object(clicked_obj.object_id)
                else:
                    self.app.select_object(None)

                self._is_dragging = True
                self._drag_start = (pos.x(), pos.y())
                self._drag_mode = 'pan'

        elif event.button() == Qt.RightButton:
            if self._creating_box:
                self._cancel_box_creation()
            else:
                self._is_dragging = True
                self._drag_start = (pos.x(), pos.y())
                self._drag_mode = 'rotate'

        elif event.button() == Qt.MiddleButton:
            self._is_dragging = True
            self._drag_start = (pos.x(), pos.y())
            self._drag_mode = 'pan'

        self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse move."""
        pos = event.position()

        if self._creating_box and self._box_start:
            self._box_end = self._screen_to_world(int(pos.x()), int(pos.y()))
            self.update()

        elif self._is_dragging and self._drag_start:
            dx = pos.x() - self._drag_start[0]
            dy = pos.y() - self._drag_start[1]

            if self._drag_mode == 'pan':
                # X (forward) -> screen right, Y (left) -> screen up
                self._pan_x -= dx / self._zoom  # drag right -> show more backward
                self._pan_y += dy / self._zoom  # drag down -> show more left

            self._drag_start = (pos.x(), pos.y())
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release."""
        if event.button() == Qt.LeftButton:
            if self._creating_box and self._box_start and self._box_end:
                self._finish_box_creation()

        self._is_dragging = False
        self._drag_start = None
        self._drag_mode = None

    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zoom."""
        delta = event.angleDelta().y()
        factor = 1.1 if delta > 0 else 0.9

        # Zoom toward mouse position
        pos = event.position()
        world_before = self._screen_to_world(int(pos.x()), int(pos.y()))

        self._zoom *= factor
        self._zoom = max(0.5, min(100, self._zoom))

        world_after = self._screen_to_world(int(pos.x()), int(pos.y()))

        # Adjust pan to keep point under cursor
        self._pan_x += world_before[0] - world_after[0]
        self._pan_y += world_before[1] - world_after[1]

        self.update()

    def keyPressEvent(self, event):
        """Handle key press."""
        if event.key() == Qt.Key_Escape:
            if self._creating_box:
                self._cancel_box_creation()
                return
        elif event.key() == Qt.Key_Plus or event.key() == Qt.Key_Equal:
            # Zoom in
            self._zoom *= 1.2
            self._zoom = min(100, self._zoom)
            self.update()
            return
        elif event.key() == Qt.Key_Minus:
            # Zoom out
            self._zoom /= 1.2
            self._zoom = max(0.5, self._zoom)
            self.update()
            return
        elif event.key() == Qt.Key_R:
            # Reset view
            self._zoom = 10.0
            self._pan_x = 0.0
            self._pan_y = 0.0
            self.update()
            return
        elif event.key() == Qt.Key_B:
            # Toggle BEV/Side view
            self.toggle_bev()
            return

        super().keyPressEvent(event)

    def _hit_test(self, world_pos: Tuple[float, float]) -> Optional[object]:
        """Test if a world position hits an annotation box."""
        if not self.app.current_annotation:
            return None

        x, y = world_pos

        for obj in self.app.current_annotation.objects:
            box = obj.box_3d
            corners = box.get_corners()[:4]  # Bottom corners

            # Simple point-in-polygon test
            if self._point_in_polygon(x, y, [(c[0], c[1]) for c in corners]):
                return obj

        return None

    def _point_in_polygon(self, x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
        """Check if point is inside polygon using ray casting."""
        n = len(polygon)
        inside = False

        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside

            j = i

        return inside
