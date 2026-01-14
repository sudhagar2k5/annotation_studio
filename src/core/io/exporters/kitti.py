"""Export annotations to KITTI format."""

from pathlib import Path
from typing import Dict, Optional
import numpy as np

from ...annotation import FrameAnnotation, ObjectAnnotation


def export_to_kitti(annotations: Dict[str, FrameAnnotation],
                    output_dir: str,
                    camera_id: int = 0) -> None:
    """Export annotations to KITTI format.

    KITTI label format (per line):
    type truncated occluded alpha bbox_2d(4) dimensions(3) location(3) rotation_y

    Args:
        annotations: Dict mapping frame_id to FrameAnnotation
        output_dir: Output directory for label files
        camera_id: Camera ID to use for 2D boxes
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for frame_id, annotation in annotations.items():
        lines = []

        for obj in annotation.objects:
            line = _object_to_kitti_line(obj, camera_id)
            if line:
                lines.append(line)

        # Write label file
        label_path = output_path / f"{frame_id}.txt"
        with open(label_path, 'w') as f:
            f.write('\n'.join(lines))


def _object_to_kitti_line(obj: ObjectAnnotation, camera_id: int) -> Optional[str]:
    """Convert an object annotation to KITTI format line.

    Returns:
        KITTI format string or None if object has no valid 2D box
    """
    # Map class names to KITTI types
    class_map = {
        "pedestrian": "Pedestrian",
        "person_sitting": "Person_sitting",
        "cyclist": "Cyclist",
        "bicycle": "Cyclist",  # Map to closest KITTI class
        "dog": "Misc",
        "cart": "Misc",
        "stroller": "Misc",
        "bench": "Misc",
        "signboard": "Misc",
        "bollard": "Misc",
    }

    kitti_type = class_map.get(obj.class_name, "Misc")

    # Get 2D box for specified camera
    cam_key = str(camera_id)
    if cam_key not in obj.box_2d or obj.box_2d[cam_key].bbox is None:
        # Use placeholder if no 2D box
        bbox_2d = [-1, -1, -1, -1]
    else:
        bbox_2d = obj.box_2d[cam_key].bbox.tolist()

    # Truncation (0-1, based on 2D box)
    truncated = 1.0 if obj.box_2d.get(cam_key) and obj.box_2d[cam_key].truncated else 0.0

    # Occlusion (KITTI uses 0-3)
    occluded = obj.occlusion

    # Alpha (observation angle, approximate from position)
    # Alpha = rotation_y - arctan(x/z)
    x, y, z = obj.box_3d.center
    alpha = obj.box_3d.rotation[2] - np.arctan2(x, max(z, 0.1))
    alpha = _normalize_angle(alpha)

    # 3D dimensions (KITTI order: height, width, length)
    l, w, h = obj.box_3d.dimensions
    dims = [h, w, l]  # KITTI uses h, w, l order

    # 3D location (KITTI uses camera frame, bottom center)
    # Convert from LiDAR frame (center) to camera frame (bottom center)
    location = [x, y, z - h/2]  # Approximate, should use extrinsic

    # Rotation y
    rotation_y = obj.box_3d.rotation[2]

    # Format line
    line = (
        f"{kitti_type} "
        f"{truncated:.2f} "
        f"{occluded} "
        f"{alpha:.2f} "
        f"{bbox_2d[0]:.2f} {bbox_2d[1]:.2f} {bbox_2d[2]:.2f} {bbox_2d[3]:.2f} "
        f"{dims[0]:.2f} {dims[1]:.2f} {dims[2]:.2f} "
        f"{location[0]:.2f} {location[1]:.2f} {location[2]:.2f} "
        f"{rotation_y:.2f}"
    )

    return line


def _normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi]."""
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def import_from_kitti(labels_dir: str,
                      frame_ids: Optional[list] = None) -> Dict[str, FrameAnnotation]:
    """Import annotations from KITTI format.

    Args:
        labels_dir: Directory containing KITTI label files
        frame_ids: Optional list of frame IDs to import

    Returns:
        Dict mapping frame_id to FrameAnnotation
    """
    from ...annotation import Box3D, Box2D

    labels_path = Path(labels_dir)
    annotations = {}

    # Map KITTI types back to our classes
    type_map = {
        "Pedestrian": "pedestrian",
        "Person_sitting": "person_sitting",
        "Cyclist": "cyclist",
        "Car": "cart",  # Best match
        "Van": "cart",
        "Truck": "cart",
        "Misc": "signboard",
    }

    if frame_ids is None:
        label_files = sorted(labels_path.glob("*.txt"))
        frame_ids = [f.stem for f in label_files]

    for frame_id in frame_ids:
        label_file = labels_path / f"{frame_id}.txt"
        if not label_file.exists():
            continue

        annotation = FrameAnnotation(frame_id=frame_id)

        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 15:
                    continue

                kitti_type = parts[0]
                truncated = float(parts[1])
                occluded = int(parts[2])
                alpha = float(parts[3])
                bbox_2d = [float(parts[4]), float(parts[5]),
                          float(parts[6]), float(parts[7])]
                dims = [float(parts[8]), float(parts[9]), float(parts[10])]  # h, w, l
                location = [float(parts[11]), float(parts[12]), float(parts[13])]
                rotation_y = float(parts[14])

                # Convert KITTI format to our format
                class_name = type_map.get(kitti_type, "signboard")

                # Convert dimensions from h,w,l to l,w,h
                box_3d = Box3D(
                    center=np.array([location[0], location[1], location[2] + dims[0]/2]),
                    dimensions=np.array([dims[2], dims[1], dims[0]]),  # l, w, h
                    rotation=np.array([0, 0, rotation_y])
                )

                # Create 2D box for camera 0
                box_2d_obj = Box2D(
                    bbox=np.array(bbox_2d) if bbox_2d[0] >= 0 else None,
                    visible=bbox_2d[0] >= 0,
                    truncated=truncated > 0,
                    projected_from_3d=False
                )

                obj = ObjectAnnotation(
                    object_id="",
                    class_name=class_name,
                    box_3d=box_3d,
                    box_2d={"0": box_2d_obj},
                    occlusion=occluded
                )

                annotation.add_object(obj)

        annotations[frame_id] = annotation

    return annotations
