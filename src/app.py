"""Main application class for Annotation Studio."""

import sys
from typing import Optional
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QObject, Signal

from .core.project import Project
from .core.annotation import ObjectAnnotation, FrameAnnotation
from .core.calibration import Calibration
from .utils.config import get_config_manager, AppConfig


class AnnotationStudio(QObject):
    """Main application controller."""

    # Signals
    project_loaded = Signal(str)  # project_path
    project_closed = Signal()
    frame_changed = Signal(str)  # frame_id
    annotation_changed = Signal(str)  # frame_id
    object_selected = Signal(str)  # object_id or empty string
    object_created = Signal(str, str)  # frame_id, object_id
    object_deleted = Signal(str, str)  # frame_id, object_id
    object_modified = Signal(str, str)  # frame_id, object_id

    def __init__(self):
        super().__init__()

        self.project: Optional[Project] = None
        self.config_manager = get_config_manager()
        self._selected_object_id: Optional[str] = None
        self._undo_stack = []
        self._redo_stack = []

    @property
    def config(self) -> AppConfig:
        """Get application configuration."""
        return self.config_manager.config

    @property
    def has_project(self) -> bool:
        """Check if a project is loaded."""
        return self.project is not None and self.project.is_loaded

    @property
    def current_frame_id(self) -> Optional[str]:
        """Get current frame ID."""
        if self.project:
            return self.project.current_frame_id
        return None

    @property
    def current_annotation(self) -> Optional[FrameAnnotation]:
        """Get annotation for current frame."""
        if self.project and self.current_frame_id:
            return self.project.get_frame_annotation(self.current_frame_id)
        return None

    @property
    def selected_object(self) -> Optional[ObjectAnnotation]:
        """Get currently selected object."""
        if self._selected_object_id and self.current_annotation:
            return self.current_annotation.get_object(self._selected_object_id)
        return None

    def open_project(self, project_path: str) -> bool:
        """Open a project.

        Args:
            project_path: Path to project directory

        Returns:
            True if successful
        """
        try:
            self.project = Project(project_path)
            self.config_manager.add_recent_project(project_path)
            self._clear_selection()
            self._clear_undo()
            self.project_loaded.emit(project_path)

            # Emit frame changed if frames exist
            if self.current_frame_id:
                self.frame_changed.emit(self.current_frame_id)

            return True
        except Exception as e:
            print(f"Error opening project: {e}")
            self.project = None
            return False

    def create_project(self, project_path: str, config=None) -> bool:
        """Create a new project.

        Args:
            project_path: Path for new project
            config: Optional project configuration

        Returns:
            True if successful
        """
        try:
            self.project = Project()
            self.project.create(project_path, config)
            self.config_manager.add_recent_project(project_path)
            self._clear_selection()
            self._clear_undo()
            self.project_loaded.emit(project_path)
            return True
        except Exception as e:
            print(f"Error creating project: {e}")
            self.project = None
            return False

    def close_project(self) -> None:
        """Close current project."""
        if self.project:
            if self.project.is_modified:
                self.save_project()
            self.project = None
            self._clear_selection()
            self._clear_undo()
            self.project_closed.emit()

    def save_project(self) -> bool:
        """Save current project.

        Returns:
            True if successful
        """
        if not self.project:
            return False

        try:
            self.project.save_annotations()
            return True
        except Exception as e:
            print(f"Error saving project: {e}")
            return False

    def go_to_frame(self, frame_idx: int) -> bool:
        """Go to specific frame by index.

        Args:
            frame_idx: Frame index

        Returns:
            True if successful
        """
        if not self.project:
            return False

        if self.project.set_current_frame(frame_idx):
            self._clear_selection()
            self.frame_changed.emit(self.current_frame_id)
            return True
        return False

    def next_frame(self) -> bool:
        """Go to next frame."""
        if not self.project:
            return False

        if self.project.next_frame():
            self._clear_selection()
            self.frame_changed.emit(self.current_frame_id)
            return True
        return False

    def prev_frame(self) -> bool:
        """Go to previous frame."""
        if not self.project:
            return False

        if self.project.prev_frame():
            self._clear_selection()
            self.frame_changed.emit(self.current_frame_id)
            return True
        return False

    def select_object(self, object_id: Optional[str]) -> None:
        """Select an object.

        Args:
            object_id: Object ID to select, or None to clear selection
        """
        self._selected_object_id = object_id
        self.object_selected.emit(object_id or "")

    def _clear_selection(self) -> None:
        """Clear object selection."""
        self._selected_object_id = None
        self.object_selected.emit("")

    def create_object(self, class_name: str, box_3d, track_id: str = None) -> Optional[ObjectAnnotation]:
        """Create a new annotation object.

        Args:
            class_name: Object class
            box_3d: 3D bounding box
            track_id: Optional track ID

        Returns:
            Created ObjectAnnotation or None
        """
        if not self.has_project or not self.current_frame_id:
            return None

        from .core.annotation import Box3D

        obj = ObjectAnnotation(
            object_id="",  # Will be auto-generated
            class_name=class_name,
            box_3d=box_3d if isinstance(box_3d, Box3D) else Box3D(**box_3d),
            track_id=track_id,
            annotator=self.config.annotator_name
        )

        # Update 2D projections
        if self.project.calibration:
            from .core.projection import update_annotation_2d_boxes
            update_annotation_2d_boxes(obj, self.project.calibration)

        # Add to current frame
        annotation = self.project.get_frame_annotation(self.current_frame_id)
        annotation.add_object(obj)
        self.project.mark_modified()

        # Record for undo
        self._record_action("create", self.current_frame_id, obj.object_id, None, obj)

        self.object_created.emit(self.current_frame_id, obj.object_id)
        self.select_object(obj.object_id)

        return obj

    def delete_object(self, object_id: str) -> bool:
        """Delete an annotation object.

        Args:
            object_id: Object ID to delete

        Returns:
            True if successful
        """
        if not self.has_project or not self.current_frame_id:
            return False

        annotation = self.current_annotation
        if not annotation:
            return False

        obj = annotation.get_object(object_id)
        if not obj:
            return False

        # Record for undo
        self._record_action("delete", self.current_frame_id, object_id, obj, None)

        annotation.remove_object(object_id)
        self.project.mark_modified()

        if self._selected_object_id == object_id:
            self._clear_selection()

        self.object_deleted.emit(self.current_frame_id, object_id)
        return True

    def modify_object(self, object_id: str, **kwargs) -> bool:
        """Modify an annotation object.

        Args:
            object_id: Object ID to modify
            **kwargs: Properties to update

        Returns:
            True if successful
        """
        if not self.has_project or not self.current_frame_id:
            return False

        annotation = self.current_annotation
        if not annotation:
            return False

        obj = annotation.get_object(object_id)
        if not obj:
            return False

        # Store old state for undo
        import copy
        old_state = copy.deepcopy(obj)

        # Apply modifications
        for key, value in kwargs.items():
            if hasattr(obj, key):
                setattr(obj, key, value)

        # Update 2D projections if 3D box changed
        if "box_3d" in kwargs and self.project.calibration:
            from .core.projection import update_annotation_2d_boxes
            update_annotation_2d_boxes(obj, self.project.calibration)

        self.project.mark_modified()

        # Record for undo
        self._record_action("modify", self.current_frame_id, object_id, old_state, obj)

        self.object_modified.emit(self.current_frame_id, object_id)
        return True

    def copy_to_next_frame(self, object_id: str) -> Optional[ObjectAnnotation]:
        """Copy an object to the next frame.

        Args:
            object_id: Object ID to copy

        Returns:
            Copied ObjectAnnotation or None
        """
        if not self.has_project:
            return None

        obj = self.current_annotation.get_object(object_id) if self.current_annotation else None
        if not obj:
            return None

        # Go to next frame
        current_idx = self.project.current_frame_idx
        if not self.project.next_frame():
            self.project.set_current_frame(current_idx)
            return None

        # Copy object
        from .core.interpolation import copy_annotation_to_frame
        copied = copy_annotation_to_frame(
            obj,
            self.current_frame_id,
            self.project.annotations,
            self.project.calibration
        )

        self.project.mark_modified()
        self.frame_changed.emit(self.current_frame_id)
        self.object_created.emit(self.current_frame_id, copied.object_id)
        self.select_object(copied.object_id)

        return copied

    def interpolate_track(self, track_id: str) -> int:
        """Interpolate a track between keyframes.

        Args:
            track_id: Track ID to interpolate

        Returns:
            Number of frames interpolated
        """
        if not self.has_project:
            return 0

        from .core.interpolation import apply_interpolation

        count = apply_interpolation(
            self.project.annotations,
            track_id,
            self.project._frame_ids,
            self.project.calibration
        )

        if count > 0:
            self.project.mark_modified()
            self.annotation_changed.emit(self.current_frame_id or "")

        return count

    def _record_action(self, action_type: str, frame_id: str,
                       object_id: str, old_state, new_state) -> None:
        """Record an action for undo/redo."""
        self._undo_stack.append({
            "type": action_type,
            "frame_id": frame_id,
            "object_id": object_id,
            "old_state": old_state,
            "new_state": new_state
        })
        self._redo_stack.clear()

        # Limit undo stack size
        max_undo = 100
        if len(self._undo_stack) > max_undo:
            self._undo_stack = self._undo_stack[-max_undo:]

    def _clear_undo(self) -> None:
        """Clear undo/redo history."""
        self._undo_stack.clear()
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        """Check if undo is available."""
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        """Check if redo is available."""
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        """Undo last action."""
        if not self._undo_stack:
            return False

        action = self._undo_stack.pop()
        self._redo_stack.append(action)

        # Apply undo
        frame_id = action["frame_id"]
        object_id = action["object_id"]

        if action["type"] == "create":
            # Undo create = delete
            if frame_id in self.project.annotations:
                self.project.annotations[frame_id].remove_object(object_id)
        elif action["type"] == "delete":
            # Undo delete = recreate
            if frame_id in self.project.annotations:
                self.project.annotations[frame_id].add_object(action["old_state"])
        elif action["type"] == "modify":
            # Undo modify = restore old state
            if frame_id in self.project.annotations:
                ann = self.project.annotations[frame_id]
                ann.remove_object(object_id)
                ann.add_object(action["old_state"])

        self.project.mark_modified()
        self.annotation_changed.emit(frame_id)
        return True

    def redo(self) -> bool:
        """Redo last undone action."""
        if not self._redo_stack:
            return False

        action = self._redo_stack.pop()
        self._undo_stack.append(action)

        # Apply redo
        frame_id = action["frame_id"]
        object_id = action["object_id"]

        if action["type"] == "create":
            # Redo create = add
            if frame_id in self.project.annotations:
                self.project.annotations[frame_id].add_object(action["new_state"])
        elif action["type"] == "delete":
            # Redo delete = remove
            if frame_id in self.project.annotations:
                self.project.annotations[frame_id].remove_object(object_id)
        elif action["type"] == "modify":
            # Redo modify = apply new state
            if frame_id in self.project.annotations:
                ann = self.project.annotations[frame_id]
                ann.remove_object(object_id)
                ann.add_object(action["new_state"])

        self.project.mark_modified()
        self.annotation_changed.emit(frame_id)
        return True


# Global application instance
_app_instance: Optional[AnnotationStudio] = None


def get_app() -> AnnotationStudio:
    """Get the global application instance."""
    global _app_instance
    if _app_instance is None:
        _app_instance = AnnotationStudio()
    return _app_instance
