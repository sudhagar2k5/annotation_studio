"""Object list panel widget."""

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem,
    QHeaderView, QPushButton, QLabel, QAbstractItemView, QMenu
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QBrush, QAction

from typing import Optional
from ..app import AnnotationStudio
from ..core.annotation import CLASSES
from ..utils.colors import get_class_color


class ObjectListPanel(QWidget):
    """Panel showing list of annotated objects."""

    object_selected = Signal(str)  # object_id

    def __init__(self, app: AnnotationStudio):
        super().__init__()

        self.app = app
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        """Setup the UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        # Header
        header = QLabel("Objects")
        header.setStyleSheet("font-weight: bold;")
        layout.addWidget(header)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["ID", "Class", "Track", "Occ"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        # Column widths
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.Fixed)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.Fixed)
        header.setSectionResizeMode(3, QHeaderView.Fixed)
        self.table.setColumnWidth(0, 40)
        self.table.setColumnWidth(2, 60)
        self.table.setColumnWidth(3, 40)

        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)

        layout.addWidget(self.table)

        # Buttons
        btn_layout = QHBoxLayout()

        self.btn_new = QPushButton("New (N)")
        self.btn_new.clicked.connect(self._on_new)
        btn_layout.addWidget(self.btn_new)

        self.btn_delete = QPushButton("Delete")
        self.btn_delete.clicked.connect(self._on_delete)
        btn_layout.addWidget(self.btn_delete)

        self.btn_copy = QPushButton("Copy Next")
        self.btn_copy.clicked.connect(self._on_copy_next)
        btn_layout.addWidget(self.btn_copy)

        layout.addLayout(btn_layout)

    def _connect_signals(self):
        """Connect signals."""
        self.app.frame_changed.connect(self._refresh)
        self.app.annotation_changed.connect(self._refresh)
        self.app.object_created.connect(self._on_object_created)
        self.app.object_deleted.connect(self._on_object_deleted)
        self.app.object_selected.connect(self._on_external_selection)

    def _refresh(self, frame_id=None):
        """Refresh the object list."""
        self.table.setRowCount(0)

        if not self.app.current_annotation:
            return

        objects = self.app.current_annotation.objects

        self.table.setRowCount(len(objects))

        for row, obj in enumerate(objects):
            # ID (shortened)
            id_item = QTableWidgetItem(str(row + 1))
            id_item.setData(Qt.UserRole, obj.object_id)
            self.table.setItem(row, 0, id_item)

            # Class with color
            class_item = QTableWidgetItem(obj.class_name)
            color = get_class_color(obj.class_name)
            class_item.setForeground(QBrush(QColor(*color)))
            self.table.setItem(row, 1, class_item)

            # Track ID
            track_item = QTableWidgetItem(obj.track_id or "-")
            self.table.setItem(row, 2, track_item)

            # Occlusion
            occ_item = QTableWidgetItem(str(obj.occlusion))
            self.table.setItem(row, 3, occ_item)

        # Restore selection
        if self.app.selected_object:
            self._select_row_by_id(self.app.selected_object.object_id)

    def _select_row_by_id(self, object_id: str):
        """Select a row by object ID."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item and item.data(Qt.UserRole) == object_id:
                self.table.selectRow(row)
                return

    def _on_selection_changed(self):
        """Handle selection change in table."""
        rows = self.table.selectedItems()
        if rows:
            item = self.table.item(rows[0].row(), 0)
            if item:
                object_id = item.data(Qt.UserRole)
                if object_id:
                    self.app.select_object(object_id)

    def _on_external_selection(self, object_id: str):
        """Handle external selection change."""
        if object_id:
            self._select_row_by_id(object_id)
        else:
            self.table.clearSelection()

    def _on_object_created(self, frame_id: str, object_id: str):
        """Handle object created."""
        self._refresh()
        self._select_row_by_id(object_id)

    def _on_object_deleted(self, frame_id: str, object_id: str):
        """Handle object deleted."""
        self._refresh()

    def _on_new(self):
        """Create new object."""
        # Signal to LiDAR viewer to start box creation
        from .main_window import MainWindow
        main_window = self.window()
        if hasattr(main_window, 'lidar_viewer'):
            main_window.lidar_viewer.start_box_creation()

    def _on_delete(self):
        """Delete selected object."""
        if self.app.selected_object:
            self.app.delete_object(self.app.selected_object.object_id)

    def _on_copy_next(self):
        """Copy selected to next frame."""
        if self.app.selected_object:
            self.app.copy_to_next_frame(self.app.selected_object.object_id)

    def _on_context_menu(self, pos):
        """Show context menu."""
        item = self.table.itemAt(pos)
        if not item:
            return

        row = item.row()
        id_item = self.table.item(row, 0)
        if not id_item:
            return

        object_id = id_item.data(Qt.UserRole)
        obj = self.app.current_annotation.get_object(object_id) if self.app.current_annotation else None
        if not obj:
            return

        menu = QMenu(self)

        # Class submenu
        class_menu = menu.addMenu("Set Class")
        for cls in CLASSES:
            action = class_menu.addAction(cls)
            action.triggered.connect(
                lambda checked, c=cls: self.app.modify_object(object_id, class_name=c)
            )

        # Occlusion submenu
        occ_menu = menu.addMenu("Set Occlusion")
        occ_labels = ["0 - Fully Visible", "1 - Partly Occluded",
                      "2 - Largely Occluded", "3 - Fully Occluded"]
        for i, label in enumerate(occ_labels):
            action = occ_menu.addAction(label)
            action.triggered.connect(
                lambda checked, o=i: self.app.modify_object(object_id, occlusion=o)
            )

        menu.addSeparator()

        # Actions
        copy_action = menu.addAction("Copy to Next Frame")
        copy_action.triggered.connect(lambda: self.app.copy_to_next_frame(object_id))

        if obj.track_id:
            interp_action = menu.addAction("Interpolate Track")
            interp_action.triggered.connect(lambda: self.app.interpolate_track(obj.track_id))

        menu.addSeparator()

        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: self.app.delete_object(object_id))

        menu.exec(self.table.viewport().mapToGlobal(pos))
