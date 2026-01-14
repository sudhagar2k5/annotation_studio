"""3D LiDAR point cloud viewer using PyQtGraph OpenGL."""

import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import Signal

import pyqtgraph as pg
import pyqtgraph.opengl as gl
from typing import Optional, List

from ..app import AnnotationStudio
from ..core.annotation import Box3D
from ..utils.colors import get_class_color


class Lidar3DViewer(QWidget):
    """3D OpenGL viewer for LiDAR point clouds with orbit controls."""

    box_selected = Signal(str)

    def __init__(self, app: AnnotationStudio):
        super().__init__()
        self.app = app

        self._points: Optional[np.ndarray] = None
        self._colors: Optional[np.ndarray] = None

        # GL items
        self._point_cloud_item: Optional[gl.GLScatterPlotItem] = None
        self._box_items: List[gl.GLLinePlotItem] = []
        self._grid_item: Optional[gl.GLGridItem] = None

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """Setup the 3D OpenGL view."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Create OpenGL widget
        self.gl_widget = gl.GLViewWidget()
        self.gl_widget.setCameraPosition(distance=40, elevation=30, azimuth=45)
        self.gl_widget.setBackgroundColor('k')
        layout.addWidget(self.gl_widget)

        # Add coordinate axes
        self._add_axes()

        # Add grid
        self._add_grid()

    def _add_axes(self):
        """Add XYZ coordinate axes."""
        # X axis (red) - forward
        x_axis = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [10, 0, 0]]),
            color=(1, 0, 0, 1), width=2
        )
        self.gl_widget.addItem(x_axis)

        # Y axis (green) - left
        y_axis = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 10, 0]]),
            color=(0, 1, 0, 1), width=2
        )
        self.gl_widget.addItem(y_axis)

        # Z axis (blue) - up
        z_axis = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 0, 5]]),
            color=(0, 0, 1, 1), width=2
        )
        self.gl_widget.addItem(z_axis)

    def _add_grid(self):
        """Add ground plane grid."""
        self._grid_item = gl.GLGridItem()
        self._grid_item.setSize(100, 100)
        self._grid_item.setSpacing(5, 5)
        self._grid_item.translate(0, 0, 0)
        self.gl_widget.addItem(self._grid_item)

    def _connect_signals(self):
        """Connect to app signals."""
        self.app.frame_changed.connect(self._on_frame_changed)
        self.app.annotation_changed.connect(self._on_annotation_changed)
        self.app.object_selected.connect(self._on_selection_changed)

    def _on_frame_changed(self, frame_id):
        """Handle frame change - load new point cloud."""
        self._load_point_cloud()
        self._update_boxes()

    def _on_annotation_changed(self, frame_id):
        """Handle annotation change."""
        self._update_boxes()

    def _on_selection_changed(self, object_id):
        """Handle selection change - highlight box."""
        self._update_boxes()
        if object_id and self.app.selected_object:
            obj = self.app.selected_object
            if obj.box_3d and obj.box_3d.center is not None:
                # Center camera on selected object
                center = obj.box_3d.center
                self.gl_widget.setCameraPosition(
                    pos=pg.Vector(center[0], center[1], center[2]),
                    distance=20
                )

    def _load_point_cloud(self):
        """Load and display point cloud."""
        self._points = None
        self._colors = None

        # Remove old point cloud
        if self._point_cloud_item is not None:
            self.gl_widget.removeItem(self._point_cloud_item)
            self._point_cloud_item = None

        if not self.app.has_project:
            return

        lidar_path = self.app.project.get_lidar_path()
        if lidar_path and lidar_path.exists():
            try:
                from ..core.io.pcd_loader import load_pcd
                self._points, self._colors, _ = load_pcd(str(lidar_path))

                if self._points is not None and len(self._points) > 0:
                    self._display_points()

            except Exception as e:
                print(f"Error loading point cloud: {e}")

    def _display_points(self):
        """Display the loaded point cloud."""
        if self._points is None or len(self._points) == 0:
            return

        # Subsample for performance
        max_points = 100000
        if len(self._points) > max_points:
            indices = np.random.choice(len(self._points), max_points, replace=False)
            points = self._points[indices]
        else:
            points = self._points

        # Color by height (Z)
        z_min, z_max = points[:, 2].min(), points[:, 2].max()
        z_range = max(z_max - z_min, 0.1)
        z_norm = (points[:, 2] - z_min) / z_range

        # Create color array (RGBA)
        colors = np.zeros((len(points), 4))
        colors[:, 0] = z_norm  # Red increases with height
        colors[:, 1] = 0.5  # Green constant
        colors[:, 2] = 1 - z_norm  # Blue decreases with height
        colors[:, 3] = 0.8  # Alpha

        # Create scatter plot item
        self._point_cloud_item = gl.GLScatterPlotItem(
            pos=points,
            color=colors,
            size=2,
            pxMode=True
        )
        self.gl_widget.addItem(self._point_cloud_item)

    def _update_boxes(self):
        """Update 3D bounding boxes."""
        # Remove old boxes
        for item in self._box_items:
            self.gl_widget.removeItem(item)
        self._box_items.clear()

        if not self.app.current_annotation:
            return

        selected_id = self.app.selected_object.object_id if self.app.selected_object else None

        for obj in self.app.current_annotation.objects:
            if obj.box_3d is not None:
                self._add_box(obj, selected=(obj.object_id == selected_id))

    def _add_box(self, obj, selected: bool = False):
        """Add a 3D bounding box."""
        box = obj.box_3d
        corners = box.get_corners()  # 8 corners

        # Get class color
        color = get_class_color(obj.class_name)
        r, g, b = color[0]/255, color[1]/255, color[2]/255

        if selected:
            # Bright yellow for selected
            line_color = (1, 1, 0, 1)
            line_width = 3
        else:
            line_color = (r, g, b, 0.8)
            line_width = 2

        # Define box edges (12 edges of a cube)
        # Bottom face: 0-1, 1-2, 2-3, 3-0
        # Top face: 4-5, 5-6, 6-7, 7-4
        # Vertical edges: 0-4, 1-5, 2-6, 3-7
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # bottom
            [4, 5], [5, 6], [6, 7], [7, 4],  # top
            [0, 4], [1, 5], [2, 6], [3, 7]   # vertical
        ]

        for edge in edges:
            pts = np.array([corners[edge[0]], corners[edge[1]]])
            line = gl.GLLinePlotItem(
                pos=pts,
                color=line_color,
                width=line_width,
                antialias=True
            )
            self.gl_widget.addItem(line)
            self._box_items.append(line)

        # Add front face indicator (direction)
        # Front is the positive X direction in local frame
        # Corners 2,3,6,7 are the front face
        front_center = (corners[2] + corners[3] + corners[6] + corners[7]) / 4
        box_center = box.center

        direction_line = gl.GLLinePlotItem(
            pos=np.array([box_center, front_center]),
            color=line_color,
            width=line_width + 1,
            antialias=True
        )
        self.gl_widget.addItem(direction_line)
        self._box_items.append(direction_line)

    def reset_view(self):
        """Reset camera to default position."""
        self.gl_widget.setCameraPosition(distance=40, elevation=30, azimuth=45)
        self.gl_widget.opts['center'] = pg.Vector(0, 0, 0)

    def set_top_view(self):
        """Set camera to top-down view."""
        self.gl_widget.setCameraPosition(distance=50, elevation=90, azimuth=0)

    def set_side_view(self):
        """Set camera to side view."""
        self.gl_widget.setCameraPosition(distance=50, elevation=0, azimuth=0)

    def set_front_view(self):
        """Set camera to front view."""
        self.gl_widget.setCameraPosition(distance=50, elevation=0, azimuth=90)
