"""Annotation file I/O operations."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from ..annotation import FrameAnnotation, ObjectAnnotation, Box3D, Box2D, CLASSES


def save_frame_annotation(annotation: FrameAnnotation, file_path: str) -> None:
    """Save a frame annotation to JSON file.

    Args:
        annotation: Frame annotation to save
        file_path: Output file path
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, 'w') as f:
        json.dump(annotation.to_dict(), f, indent=2)


def load_frame_annotation(file_path: str) -> Optional[FrameAnnotation]:
    """Load a frame annotation from JSON file.

    Args:
        file_path: Path to JSON file

    Returns:
        FrameAnnotation or None if file doesn't exist
    """
    file_path = Path(file_path)
    if not file_path.exists():
        return None

    with open(file_path, 'r') as f:
        data = json.load(f)

    return FrameAnnotation.from_dict(data)


def load_all_annotations(annotations_dir: str) -> Dict[str, FrameAnnotation]:
    """Load all annotations from a directory.

    Args:
        annotations_dir: Directory containing annotation JSON files

    Returns:
        Dict mapping frame_id to FrameAnnotation
    """
    annotations_dir = Path(annotations_dir)
    annotations = {}

    if not annotations_dir.exists():
        return annotations

    for json_file in sorted(annotations_dir.glob("*.json")):
        frame_id = json_file.stem
        annotation = load_frame_annotation(str(json_file))
        if annotation:
            annotations[frame_id] = annotation

    return annotations


def save_all_annotations(annotations: Dict[str, FrameAnnotation],
                         annotations_dir: str) -> None:
    """Save all annotations to a directory.

    Args:
        annotations: Dict mapping frame_id to FrameAnnotation
        annotations_dir: Output directory
    """
    annotations_dir = Path(annotations_dir)
    annotations_dir.mkdir(parents=True, exist_ok=True)

    for frame_id, annotation in annotations.items():
        file_path = annotations_dir / f"{frame_id}.json"
        save_frame_annotation(annotation, str(file_path))


def merge_annotations(base: FrameAnnotation,
                      overlay: FrameAnnotation,
                      overwrite: bool = False) -> FrameAnnotation:
    """Merge two frame annotations.

    Args:
        base: Base annotation
        overlay: Annotation to merge in
        overwrite: If True, overlay objects replace base objects with same ID

    Returns:
        Merged FrameAnnotation
    """
    result = FrameAnnotation(frame_id=base.frame_id)
    result.metadata = {**base.metadata, **overlay.metadata}

    # Add base objects
    object_ids = set()
    for obj in base.objects:
        result.objects.append(obj)
        object_ids.add(obj.object_id)

    # Add/merge overlay objects
    for obj in overlay.objects:
        if obj.object_id in object_ids:
            if overwrite:
                # Replace existing
                result.remove_object(obj.object_id)
                result.add_object(obj)
        else:
            result.add_object(obj)
            object_ids.add(obj.object_id)

    return result


def get_annotation_statistics(annotations: Dict[str, FrameAnnotation]) -> Dict[str, Any]:
    """Get statistics about annotations.

    Args:
        annotations: Dict mapping frame_id to FrameAnnotation

    Returns:
        Dictionary with statistics
    """
    stats = {
        "total_frames": len(annotations),
        "total_objects": 0,
        "class_counts": {cls: 0 for cls in CLASSES},
        "frames_with_objects": 0,
        "objects_per_frame": [],
        "track_count": 0,
        "tracked_objects": 0,
    }

    track_ids = set()

    for annotation in annotations.values():
        num_objects = len(annotation.objects)
        stats["total_objects"] += num_objects
        stats["objects_per_frame"].append(num_objects)

        if num_objects > 0:
            stats["frames_with_objects"] += 1

        for obj in annotation.objects:
            if obj.class_name in stats["class_counts"]:
                stats["class_counts"][obj.class_name] += 1

            if obj.track_id:
                track_ids.add(obj.track_id)
                stats["tracked_objects"] += 1

    stats["track_count"] = len(track_ids)

    if stats["objects_per_frame"]:
        stats["avg_objects_per_frame"] = sum(stats["objects_per_frame"]) / len(stats["objects_per_frame"])
        stats["max_objects_per_frame"] = max(stats["objects_per_frame"])
    else:
        stats["avg_objects_per_frame"] = 0
        stats["max_objects_per_frame"] = 0

    del stats["objects_per_frame"]  # Remove raw data

    return stats


def validate_annotation(annotation: FrameAnnotation) -> List[str]:
    """Validate a frame annotation and return list of issues.

    Args:
        annotation: Frame annotation to validate

    Returns:
        List of issue descriptions (empty if valid)
    """
    issues = []

    for i, obj in enumerate(annotation.objects):
        prefix = f"Object {i} ({obj.object_id[:8]}...)"

        # Check class
        if obj.class_name not in CLASSES:
            issues.append(f"{prefix}: Unknown class '{obj.class_name}'")

        # Check 3D box
        if obj.box_3d is None:
            issues.append(f"{prefix}: Missing 3D box")
        else:
            # Check dimensions are positive
            if any(d <= 0 for d in obj.box_3d.dimensions):
                issues.append(f"{prefix}: Invalid dimensions {obj.box_3d.dimensions}")

        # Check occlusion value
        if obj.occlusion not in [0, 1, 2, 3]:
            issues.append(f"{prefix}: Invalid occlusion value {obj.occlusion}")

        # Check 2D boxes
        for cam_id, box_2d in obj.box_2d.items():
            if box_2d.visible and box_2d.bbox is not None:
                x1, y1, x2, y2 = box_2d.bbox
                if x2 <= x1 or y2 <= y1:
                    issues.append(f"{prefix}: Invalid 2D box for camera {cam_id}")

    return issues


def export_to_simple_format(annotations: Dict[str, FrameAnnotation],
                            output_path: str) -> None:
    """Export annotations to a simple CSV-like format for analysis.

    Args:
        annotations: Dict mapping frame_id to FrameAnnotation
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "frame_id,object_id,class,track_id,x,y,z,length,width,height,yaw,occlusion"
    ]

    for frame_id in sorted(annotations.keys()):
        annotation = annotations[frame_id]
        for obj in annotation.objects:
            box = obj.box_3d
            line = (
                f"{frame_id},{obj.object_id},{obj.class_name},"
                f"{obj.track_id or ''},"
                f"{box.center[0]:.3f},{box.center[1]:.3f},{box.center[2]:.3f},"
                f"{box.dimensions[0]:.3f},{box.dimensions[1]:.3f},{box.dimensions[2]:.3f},"
                f"{box.rotation[2]:.4f},{obj.occlusion}"
            )
            lines.append(line)

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))


def import_from_simple_format(input_path: str) -> Dict[str, FrameAnnotation]:
    """Import annotations from simple CSV format.

    Args:
        input_path: Path to CSV file

    Returns:
        Dict mapping frame_id to FrameAnnotation
    """
    import uuid

    annotations = {}

    with open(input_path, 'r') as f:
        lines = f.readlines()

    # Skip header
    for line in lines[1:]:
        parts = line.strip().split(',')
        if len(parts) < 12:
            continue

        frame_id = parts[0]
        object_id = parts[1] or str(uuid.uuid4())
        class_name = parts[2]
        track_id = parts[3] or None

        box_3d = Box3D(
            center=[float(parts[4]), float(parts[5]), float(parts[6])],
            dimensions=[float(parts[7]), float(parts[8]), float(parts[9])],
            rotation=[0, 0, float(parts[10])]
        )

        obj = ObjectAnnotation(
            object_id=object_id,
            class_name=class_name,
            box_3d=box_3d,
            track_id=track_id,
            occlusion=int(parts[11])
        )

        if frame_id not in annotations:
            annotations[frame_id] = FrameAnnotation(frame_id=frame_id)

        annotations[frame_id].add_object(obj)

    return annotations
