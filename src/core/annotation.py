"""Data structures for annotations."""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any
from datetime import datetime
import uuid
import numpy as np


# Target classes for wheelchair navigation perception
CLASSES = [
    "pedestrian",      # 0 - Walking person (High priority)
    "person_sitting",  # 1 - Person on bench/chair/ground (High priority)
    "cyclist",         # 2 - Person riding bicycle (High priority)
    "bicycle",         # 3 - Parked/standalone bicycle (Medium priority)
    "dog",             # 4 - Any size dog (Medium priority)
    "cart",            # 5 - Shopping cart, luggage cart (Medium priority)
    "stroller",        # 6 - Baby stroller/pram (High priority)
    "bench",           # 7 - Park bench, bus stop bench (Low priority)
    "signboard",       # 8 - Standing signs, A-frames (Low priority)
    "bollard",         # 9 - Posts, poles blocking path (Medium priority)
    "car",             # 10 - Vehicle (detected by YOLO)
    "truck",           # 11 - Large vehicle
    "bus",             # 12 - Bus
    "motorcycle",      # 13 - Motorcycle
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}


@dataclass
class Box3D:
    """3D bounding box in LiDAR coordinate frame."""
    center: np.ndarray  # [x, y, z] in meters
    dimensions: np.ndarray  # [length, width, height] in meters
    rotation: np.ndarray  # [roll, pitch, yaw] in radians (typically only yaw used)

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64)
        self.dimensions = np.asarray(self.dimensions, dtype=np.float64)
        self.rotation = np.asarray(self.rotation, dtype=np.float64)

    def get_corners(self) -> np.ndarray:
        """Get 8 corners of the 3D bounding box.

        Returns:
            np.ndarray: Shape (8, 3) array of corner coordinates.
            Corner order: bottom-back-left, bottom-back-right, bottom-front-right,
                         bottom-front-left, top-back-left, top-back-right,
                         top-front-right, top-front-left
        """
        l, w, h = self.dimensions
        yaw = self.rotation[2]

        # Half dimensions
        l2, w2, h2 = l / 2, w / 2, h / 2

        # Corners in local frame (centered at origin)
        corners_local = np.array([
            [-l2, -w2, -h2],  # 0: bottom-back-left
            [-l2,  w2, -h2],  # 1: bottom-back-right
            [ l2,  w2, -h2],  # 2: bottom-front-right
            [ l2, -w2, -h2],  # 3: bottom-front-left
            [-l2, -w2,  h2],  # 4: top-back-left
            [-l2,  w2,  h2],  # 5: top-back-right
            [ l2,  w2,  h2],  # 6: top-front-right
            [ l2, -w2,  h2],  # 7: top-front-left
        ])

        # Rotation matrix (yaw only)
        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        R = np.array([
            [cos_yaw, -sin_yaw, 0],
            [sin_yaw,  cos_yaw, 0],
            [0,        0,       1]
        ])

        # Rotate and translate corners
        corners_world = (R @ corners_local.T).T + self.center

        return corners_world

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "center": self.center.tolist(),
            "dimensions": self.dimensions.tolist(),
            "rotation": self.rotation.tolist()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Box3D":
        """Create Box3D from dictionary."""
        return cls(
            center=np.array(data["center"]),
            dimensions=np.array(data["dimensions"]),
            rotation=np.array(data["rotation"])
        )


@dataclass
class Box2D:
    """2D bounding box in camera image coordinates."""
    bbox: Optional[np.ndarray]  # [x_min, y_min, x_max, y_max] in pixels, None if not visible
    visible: bool = True
    truncated: bool = False
    projected_from_3d: bool = True

    def __post_init__(self):
        if self.bbox is not None:
            self.bbox = np.asarray(self.bbox, dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "bbox": self.bbox.tolist() if self.bbox is not None else None,
            "visible": self.visible,
            "truncated": self.truncated,
            "projected_from_3d": self.projected_from_3d
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Box2D":
        """Create Box2D from dictionary."""
        bbox = np.array(data["bbox"]) if data.get("bbox") is not None else None
        return cls(
            bbox=bbox,
            visible=data.get("visible", True),
            truncated=data.get("truncated", False),
            projected_from_3d=data.get("projected_from_3d", True)
        )


@dataclass
class ObjectAnnotation:
    """Complete annotation for a single object."""
    object_id: str
    class_name: str
    box_3d: Box3D
    box_2d: Dict[str, Box2D] = field(default_factory=dict)  # camera_id -> Box2D
    track_id: Optional[str] = None
    occlusion: float = 0.0  # 0.0=fully visible, 1.0=fully occluded/exited FOV
    attributes: Dict[str, bool] = field(default_factory=dict)
    annotator: str = ""
    timestamp: str = ""
    notes: str = ""

    def __post_init__(self):
        if not self.object_id:
            self.object_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
        if not self.attributes:
            self.attributes = {
                "stationary": False,
                "sitting": False,
                "group": False
            }

    @property
    def class_id(self) -> int:
        """Get numeric class ID."""
        return CLASS_TO_ID.get(self.class_name, -1)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "object_id": self.object_id,
            "class": self.class_name,
            "track_id": self.track_id,
            "box_3d": self.box_3d.to_dict(),
            "box_2d": {k: v.to_dict() for k, v in self.box_2d.items()},
            "occlusion": self.occlusion,
            "attributes": self.attributes,
            "annotator": self.annotator,
            "timestamp": self.timestamp,
            "notes": self.notes
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectAnnotation":
        """Create ObjectAnnotation from dictionary."""
        box_2d = {}
        if "box_2d" in data:
            for cam_id, box_data in data["box_2d"].items():
                box_2d[cam_id] = Box2D.from_dict(box_data)

        return cls(
            object_id=data["object_id"],
            class_name=data["class"],
            box_3d=Box3D.from_dict(data["box_3d"]),
            box_2d=box_2d,
            track_id=data.get("track_id"),
            occlusion=data.get("occlusion", 0),
            attributes=data.get("attributes", {}),
            annotator=data.get("annotator", ""),
            timestamp=data.get("timestamp", ""),
            notes=data.get("notes", "")
        )


@dataclass
class FrameAnnotation:
    """All annotations for a single frame."""
    frame_id: str  # e.g., "000000"
    objects: List[ObjectAnnotation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_object(self, obj: ObjectAnnotation) -> None:
        """Add an object annotation."""
        self.objects.append(obj)

    def remove_object(self, object_id: str) -> bool:
        """Remove an object by ID. Returns True if found and removed."""
        for i, obj in enumerate(self.objects):
            if obj.object_id == object_id:
                del self.objects[i]
                return True
        return False

    def get_object(self, object_id: str) -> Optional[ObjectAnnotation]:
        """Get an object by ID."""
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        return None

    def get_objects_by_track(self, track_id: str) -> List[ObjectAnnotation]:
        """Get all objects with a specific track ID."""
        return [obj for obj in self.objects if obj.track_id == track_id]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "frame_id": self.frame_id,
            "objects": [obj.to_dict() for obj in self.objects],
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameAnnotation":
        """Create FrameAnnotation from dictionary."""
        objects = [ObjectAnnotation.from_dict(obj) for obj in data.get("objects", [])]
        return cls(
            frame_id=data["frame_id"],
            objects=objects,
            metadata=data.get("metadata", {})
        )
