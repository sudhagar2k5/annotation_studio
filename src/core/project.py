"""Project management for Annotation Studio."""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from .annotation import FrameAnnotation
from .calibration import Calibration, get_calibration_manager, reset_calibration_manager


@dataclass
class ProjectConfig:
    """Project configuration."""
    project_name: str = "untitled"
    lidar_type: str = "velodyne_vlp16"
    lidar_frame_id: str = "lidar"
    num_cameras: int = 4
    camera_names: List[str] = field(default_factory=lambda: [
        "front_left", "front_right", "rear_left", "rear_right"
    ])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_name": self.project_name,
            "lidar": {
                "type": self.lidar_type,
                "frame_id": self.lidar_frame_id
            },
            "num_cameras": self.num_cameras,
            "camera_names": self.camera_names
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProjectConfig":
        lidar_data = data.get("lidar", {})
        return cls(
            project_name=data.get("project_name", "untitled"),
            lidar_type=lidar_data.get("type", "velodyne_vlp16"),
            lidar_frame_id=lidar_data.get("frame_id", "lidar"),
            num_cameras=data.get("num_cameras", 4),
            camera_names=data.get("camera_names", [
                "front_left", "front_right", "rear_left", "rear_right"
            ])
        )


class Project:
    """Manages an annotation project."""

    def __init__(self, project_path: Optional[str] = None):
        self.project_path: Optional[Path] = None
        self.config: ProjectConfig = ProjectConfig()
        self.calibration: Optional[Calibration] = None
        self.annotations: Dict[str, FrameAnnotation] = {}  # frame_id -> FrameAnnotation
        self._frame_ids: List[str] = []
        self._current_frame_idx: int = 0
        self._modified: bool = False

        if project_path:
            self.load(project_path)

    @property
    def is_loaded(self) -> bool:
        """Check if a project is loaded."""
        return self.project_path is not None

    @property
    def is_modified(self) -> bool:
        """Check if project has unsaved changes."""
        return self._modified

    @property
    def frame_count(self) -> int:
        """Get total number of frames."""
        return len(self._frame_ids)

    @property
    def current_frame_idx(self) -> int:
        """Get current frame index."""
        return self._current_frame_idx

    @property
    def current_frame_id(self) -> Optional[str]:
        """Get current frame ID."""
        if 0 <= self._current_frame_idx < len(self._frame_ids):
            return self._frame_ids[self._current_frame_idx]
        return None

    def load(self, project_path: str) -> None:
        """Load a project from disk."""
        self.project_path = Path(project_path)

        if not self.project_path.exists():
            raise FileNotFoundError(f"Project path does not exist: {project_path}")

        # Load config
        config_path = self.project_path / "config.json"
        project_json_path = self.project_path / "project.json"

        if config_path.exists():
            with open(config_path, 'r') as f:
                data = json.load(f)
                self.config = ProjectConfig.from_dict(data)
                self.calibration = Calibration.from_dict(data)
        elif project_json_path.exists():
            with open(project_json_path, 'r') as f:
                data = json.load(f)
                self.config = ProjectConfig.from_dict(data)

        # Load calibration from calibration folder if available
        calib_path = self.project_path / "calibration" / "calibration.json"
        if calib_path.exists():
            # Reset and load calibration manager with the file
            reset_calibration_manager()
            get_calibration_manager(str(calib_path))
            print(f"Loaded calibration from {calib_path}")

        # Discover frames from LiDAR folder
        self._discover_frames()

        # Load existing annotations
        self._load_annotations()

        self._modified = False

    def _discover_frames(self) -> None:
        """Discover available frames from LiDAR folder."""
        self._frame_ids = []
        lidar_path = self.project_path / "lidar"

        if lidar_path.exists():
            pcd_files = sorted(lidar_path.glob("*.pcd"))
            self._frame_ids = [f.stem for f in pcd_files]

        # If no PCD files, try to discover from camera folders
        if not self._frame_ids:
            for cam_idx in range(self.config.num_cameras):
                cam_path = self.project_path / f"camera_{cam_idx}"
                if cam_path.exists():
                    image_files = sorted(cam_path.glob("*.jpg")) + sorted(cam_path.glob("*.png"))
                    self._frame_ids = [f.stem for f in image_files]
                    if self._frame_ids:
                        break

    def _load_annotations(self) -> None:
        """Load all existing annotations."""
        self.annotations = {}
        annotations_path = self.project_path / "annotations"

        if annotations_path.exists():
            for json_file in annotations_path.glob("*.json"):
                frame_id = json_file.stem
                with open(json_file, 'r') as f:
                    data = json.load(f)
                    self.annotations[frame_id] = FrameAnnotation.from_dict(data)

    def create(self, project_path: str, config: Optional[ProjectConfig] = None) -> None:
        """Create a new project."""
        self.project_path = Path(project_path)
        self.config = config or ProjectConfig()

        # Create directory structure
        self.project_path.mkdir(parents=True, exist_ok=True)
        (self.project_path / "lidar").mkdir(exist_ok=True)
        (self.project_path / "annotations").mkdir(exist_ok=True)

        for cam_idx in range(self.config.num_cameras):
            (self.project_path / f"camera_{cam_idx}").mkdir(exist_ok=True)

        # Save initial config
        self.save_config()

        self._frame_ids = []
        self.annotations = {}
        self._current_frame_idx = 0
        self._modified = False

    def save_config(self) -> None:
        """Save project configuration."""
        if not self.project_path:
            return

        config_data = self.config.to_dict()
        if self.calibration:
            config_data["cameras"] = self.calibration.to_dict()["cameras"]

        config_path = self.project_path / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config_data, f, indent=2)

    def save_annotations(self) -> None:
        """Save all annotations to disk."""
        if not self.project_path:
            return

        annotations_path = self.project_path / "annotations"
        annotations_path.mkdir(exist_ok=True)

        for frame_id, annotation in self.annotations.items():
            file_path = annotations_path / f"{frame_id}.json"
            with open(file_path, 'w') as f:
                json.dump(annotation.to_dict(), f, indent=2)

        self._modified = False

    def save_frame_annotation(self, frame_id: str) -> None:
        """Save annotation for a specific frame."""
        if not self.project_path or frame_id not in self.annotations:
            return

        annotations_path = self.project_path / "annotations"
        annotations_path.mkdir(exist_ok=True)

        file_path = annotations_path / f"{frame_id}.json"
        with open(file_path, 'w') as f:
            json.dump(self.annotations[frame_id].to_dict(), f, indent=2)

    def get_frame_annotation(self, frame_id: str) -> FrameAnnotation:
        """Get annotation for a frame, creating if it doesn't exist."""
        if frame_id not in self.annotations:
            self.annotations[frame_id] = FrameAnnotation(frame_id=frame_id)
        return self.annotations[frame_id]

    def set_current_frame(self, idx: int) -> bool:
        """Set current frame by index. Returns True if successful."""
        if 0 <= idx < len(self._frame_ids):
            self._current_frame_idx = idx
            return True
        return False

    def next_frame(self) -> bool:
        """Go to next frame. Returns True if successful."""
        return self.set_current_frame(self._current_frame_idx + 1)

    def prev_frame(self) -> bool:
        """Go to previous frame. Returns True if successful."""
        return self.set_current_frame(self._current_frame_idx - 1)

    def get_lidar_path(self, frame_id: Optional[str] = None) -> Optional[Path]:
        """Get path to LiDAR PCD file for a frame."""
        frame_id = frame_id or self.current_frame_id
        if not self.project_path or not frame_id:
            return None
        return self.project_path / "lidar" / f"{frame_id}.pcd"

    def get_camera_path(self, camera_idx: int, frame_id: Optional[str] = None) -> Optional[Path]:
        """Get path to camera image for a frame."""
        frame_id = frame_id or self.current_frame_id
        if not self.project_path or not frame_id:
            return None

        # Try cameras/camera_X structure first (KITTI/Waymo style)
        cam_folder = self.project_path / "cameras" / f"camera_{camera_idx}"
        if not cam_folder.exists():
            # Fallback to camera_X structure
            cam_folder = self.project_path / f"camera_{camera_idx}"

        if not cam_folder.exists():
            return None

        # Try common image extensions
        for ext in [".jpg", ".jpeg", ".png"]:
            path = cam_folder / f"{frame_id}{ext}"
            if path.exists():
                return path

        return None

    def mark_modified(self) -> None:
        """Mark project as having unsaved changes."""
        self._modified = True

    def get_all_track_ids(self) -> List[str]:
        """Get all unique track IDs across all annotations."""
        track_ids = set()
        for annotation in self.annotations.values():
            for obj in annotation.objects:
                if obj.track_id:
                    track_ids.add(obj.track_id)
        return sorted(track_ids)

    def get_track_frames(self, track_id: str) -> List[str]:
        """Get all frame IDs that contain a specific track."""
        frames = []
        for frame_id in self._frame_ids:
            if frame_id in self.annotations:
                for obj in self.annotations[frame_id].objects:
                    if obj.track_id == track_id:
                        frames.append(frame_id)
                        break
        return frames
