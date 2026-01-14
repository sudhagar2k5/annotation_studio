"""Camera image viewer widget."""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QFrame,
    QSizePolicy
)
from PySide6.QtCore import Qt, Signal, QRect
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QImage, QPixmap, QMouseEvent

import numpy as np
from typing import Optional, Tuple, List
from ..app import AnnotationStudio
from ..utils.colors import get_class_color


class CameraView(QWidget):
    """Single camera view widget."""

    clicked = Signal(int)  # camera_id
    box_selected = Signal(int, str)
    box_edited = Signal(str, list)  # camera_id, object_id

    def __init__(self, camera_id: int, camera_name: str, app: AnnotationStudio):
        super().__init__()

        self.camera_id = camera_id
        self.camera_name = camera_name
        self.app = app

        self._image: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._show_annotations = True
        self._scale = 1.0
        self._offset = (0, 0)

        self._setup_ui()

    def _setup_ui(self):
        """Setup the UI."""
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        # Frame styling
        self.setFrameStyle(QFrame.Box | QFrame.Plain)
        self.setLineWidth(1)

    def setFrameStyle(self, style):
        """Compatibility method."""
        pass

    def setLineWidth(self, width):
        """Compatibility method."""
        pass

    def set_image(self, image: Optional[np.ndarray]):
        """Set the image to display."""
        self._image = image

        if image is not None:
            # Convert numpy array to QPixmap
            h, w = image.shape[:2]
            if len(image.shape) == 3:
                bytes_per_line = 3 * w
                q_image = QImage(
                    image.data, w, h, bytes_per_line, QImage.Format_RGB888
                )
            else:
                bytes_per_line = w
                q_image = QImage(
                    image.data, w, h, bytes_per_line, QImage.Format_Grayscale8
                )

            self._pixmap = QPixmap.fromImage(q_image)
        else:
            self._pixmap = None

        self._calculate_scale()
        self.update()

    def _calculate_scale(self):
        """Calculate scale and offset to fit image in widget."""
        if self._pixmap is None:
            self._scale = 1.0
            self._offset = (0, 0)
            return

        img_w, img_h = self._pixmap.width(), self._pixmap.height()
        widget_w, widget_h = self.width(), self.height()

        if img_w == 0 or img_h == 0:
            return

        # Calculate scale to fit
        scale_w = widget_w / img_w
        scale_h = widget_h / img_h
        self._scale = min(scale_w, scale_h)

        # Calculate offset to center
        scaled_w = img_w * self._scale
        scaled_h = img_h * self._scale
        self._offset = (
            (widget_w - scaled_w) / 2,
            (widget_h - scaled_h) / 2
        )

    def _image_to_widget(self, x: float, y: float) -> Tuple[int, int]:
        """Convert image coordinates to widget coordinates."""
        wx = int(x * self._scale + self._offset[0])
        wy = int(y * self._scale + self._offset[1])
        return wx, wy

    def _widget_to_image(self, wx: int, wy: int) -> Tuple[float, float]:
        """Convert widget coordinates to image coordinates."""
        x = (wx - self._offset[0]) / self._scale
        y = (wy - self._offset[1]) / self._scale
        return x, y

    def paintEvent(self, event):
        """Paint the widget."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        # Background
        painter.fillRect(self.rect(), QColor(40, 40, 40))

        # Draw image
        if self._pixmap:
            self._calculate_scale()
            scaled_pixmap = self._pixmap.scaled(
                int(self._pixmap.width() * self._scale),
                int(self._pixmap.height() * self._scale),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            painter.drawPixmap(int(self._offset[0]), int(self._offset[1]), scaled_pixmap)
        else:
            # No image placeholder
            painter.setPen(QColor(100, 100, 100))
            painter.drawText(self.rect(), Qt.AlignCenter, f"No image\n{self.camera_name}")

        # Draw annotations
        if self._show_annotations and self.app.current_annotation:
            self._draw_annotations(painter)

        # Draw camera label
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(5, 15, self.camera_name)

    def _draw_annotations(self, painter: QPainter):
        """Draw 2D bounding boxes."""
        if not self.app.current_annotation:
            return

        selected_id = self.app.selected_object.object_id if self.app.selected_object else None
        cam_key = str(self.camera_id)

        for obj in self.app.current_annotation.objects:
            if cam_key not in obj.box_2d:
                continue

            box_2d = obj.box_2d[cam_key]
            if not box_2d.visible or box_2d.bbox is None:
                continue

            self._draw_box_2d(painter, obj, box_2d.bbox, selected=obj.object_id == selected_id)

    def _draw_box_2d(self, painter: QPainter, obj, bbox: np.ndarray, selected: bool = False):
        """Draw a 2D bounding box."""
        color = get_class_color(obj.class_name)

        # Convert to widget coordinates
        x1, y1 = self._image_to_widget(bbox[0], bbox[1])
        x2, y2 = self._image_to_widget(bbox[2], bbox[3])

        # Setup pen
        pen = QPen(QColor(*color))
        pen.setWidth(3 if selected else 2)
        if obj.occlusion >= 0.5:  # Show dashed line if 50%+ occluded
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)

        # Draw rectangle
        painter.drawRect(x1, y1, x2 - x1, y2 - y1)

        # Draw label with ID
        short_id = obj.object_id[:6] if obj.object_id else "?"
        if obj.track_id:
            label = f"T{obj.track_id} {obj.class_name}"
        else:
            label = f"#{short_id} {obj.class_name}"

        # Label background
        label_width = len(label) * 8 + 8
        painter.fillRect(x1, y1 - 20, label_width, 18, QColor(*color))

        # Label text
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(x1 + 4, y1 - 5, label)
        
        # Draw resize handles if selected
        if selected:
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            hs = 6
            for hx, hy in [(x1-hs//2, y1-hs//2), (x2-hs//2, y1-hs//2),
                           (x1-hs//2, y2-hs//2), (x2-hs//2, y2-hs//2)]:
                painter.drawRect(hx, hy, hs, hs)

    def resizeEvent(self, event):
        """Handle resize."""
        self._calculate_scale()
        super().resizeEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press."""
        if event.button() == Qt.LeftButton:
            self.clicked.emit(self.camera_id)

            # Check for box selection
            pos = event.position()
            img_pos = self._widget_to_image(int(pos.x()), int(pos.y()))

            selected = self._hit_test(img_pos)
            if selected:
                self.box_selected.emit(self.camera_id, selected.object_id)

    def _hit_test(self, img_pos: Tuple[float, float]) -> Optional[object]:
        """Test if image position hits a box."""
        if not self.app.current_annotation:
            return None

        x, y = img_pos
        cam_key = str(self.camera_id)

        for obj in self.app.current_annotation.objects:
            if cam_key not in obj.box_2d:
                continue

            box_2d = obj.box_2d[cam_key]
            if not box_2d.visible or box_2d.bbox is None:
                continue

            bbox = box_2d.bbox
            if bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]:
                return obj

        return None

    def toggle_annotations(self):
        """Toggle annotation visibility."""
        self._show_annotations = not self._show_annotations
        self.update()


class CameraPanel(QWidget):
    """Panel containing multiple camera views."""

    def __init__(self, app: AnnotationStudio):
        super().__init__()

        self.app = app
        self.camera_views: List[CameraView] = []
        self._expanded_camera: Optional[int] = None

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """Setup the UI."""
        self.layout = QGridLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(2)

        # Create 4 camera views in 2x2 grid
        camera_names = ["Front-Left", "Front-Right", "Rear-Left", "Rear-Right"]

        for i, name in enumerate(camera_names):
            view = CameraView(i, name, self.app)
            view.clicked.connect(self._on_camera_clicked)
            view.box_selected.connect(self._on_box_selected)
            self.camera_views.append(view)

            row, col = divmod(i, 2)
            self.layout.addWidget(view, row, col)

    def _connect_signals(self):
        """Connect signals."""
        self.app.frame_changed.connect(self._on_frame_changed)
        self.app.annotation_changed.connect(self._on_annotation_changed)

    def _on_frame_changed(self, frame_id):
        """Handle frame change."""
        self._load_images()

    def _on_annotation_changed(self, frame_id):
        """Handle annotation change."""
        for view in self.camera_views:
            view.update()

    def _load_images(self):
        """Load images for current frame."""
        if not self.app.has_project:
            for view in self.camera_views:
                view.set_image(None)
            return

        from ..core.io.image_loader import load_image

        for i, view in enumerate(self.camera_views):
            img_path = self.app.project.get_camera_path(i)
            if img_path and img_path.exists():
                img = load_image(str(img_path), as_rgb=True)
                view.set_image(img)
            else:
                view.set_image(None)

    def _on_camera_clicked(self, camera_id: int):
        """Handle camera view clicked."""
        if self._expanded_camera == camera_id:
            # Collapse back to grid
            self._collapse_view()
        else:
            # Expand this camera
            self._expand_view(camera_id)

    def _expand_view(self, camera_id: int):
        """Expand a single camera view."""
        self._expanded_camera = camera_id

        for i, view in enumerate(self.camera_views):
            if i == camera_id:
                self.layout.addWidget(view, 0, 0, 2, 2)
                view.show()
            else:
                view.hide()

    def _collapse_view(self):
        """Collapse back to 2x2 grid."""
        self._expanded_camera = None

        for i, view in enumerate(self.camera_views):
            row, col = divmod(i, 2)
            self.layout.addWidget(view, row, col)
            view.show()

    def _on_box_selected(self, camera_id: int, object_id: str):
        """Handle box selection in camera view."""
        self.app.select_object(object_id)

    def toggle_annotations(self):
        """Toggle annotations on all camera views."""
        for view in self.camera_views:
            view.toggle_annotations()
