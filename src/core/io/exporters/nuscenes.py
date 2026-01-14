"""Export annotations to nuScenes format."""

import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

import numpy as np

from ...annotation import FrameAnnotation, ObjectAnnotation, CLASSES


def export_to_nuscenes(annotations: Dict[str, FrameAnnotation],
                       output_dir: str,
                       scene_name: str = "scene_001") -> None:
    """Export annotations to nuScenes-like format.

    This creates a simplified nuScenes-style structure with:
    - sample_annotation.json: List of all 3D annotations
    - category.json: Category definitions

    Args:
        annotations: Dict mapping frame_id to FrameAnnotation
        output_dir: Output directory
        scene_name: Name of the scene
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create category mapping
    categories = []
    category_tokens = {}

    for idx, class_name in enumerate(CLASSES):
        token = str(uuid.uuid4())
        category_tokens[class_name] = token
        categories.append({
            "token": token,
            "name": class_name,
            "description": f"Class {idx}: {class_name}"
        })

    # Create sample and annotation data
    samples = []
    sample_annotations = []

    for frame_idx, (frame_id, annotation) in enumerate(sorted(annotations.items())):
        sample_token = str(uuid.uuid4())

        samples.append({
            "token": sample_token,
            "timestamp": frame_idx * 100000,  # Mock timestamp
            "scene_token": scene_name,
            "filename": f"lidar/{frame_id}.pcd"
        })

        for obj in annotation.objects:
            ann_token = str(uuid.uuid4())

            # Convert rotation to quaternion (yaw only)
            yaw = obj.box_3d.rotation[2]
            quat = _yaw_to_quaternion(yaw)

            sample_annotations.append({
                "token": ann_token,
                "sample_token": sample_token,
                "instance_token": obj.track_id or str(uuid.uuid4()),
                "category_token": category_tokens.get(obj.class_name, category_tokens["pedestrian"]),
                "attribute_tokens": [],
                "visibility_token": str(3 - obj.occlusion),  # Convert to visibility (3=high, 0=low)
                "translation": obj.box_3d.center.tolist(),
                "size": [
                    obj.box_3d.dimensions[1],  # width
                    obj.box_3d.dimensions[0],  # length
                    obj.box_3d.dimensions[2]   # height
                ],
                "rotation": quat.tolist(),
                "num_lidar_pts": -1,  # Unknown
                "num_radar_pts": 0
            })

    # Write output files
    with open(output_path / "category.json", 'w') as f:
        json.dump(categories, f, indent=2)

    with open(output_path / "sample.json", 'w') as f:
        json.dump(samples, f, indent=2)

    with open(output_path / "sample_annotation.json", 'w') as f:
        json.dump(sample_annotations, f, indent=2)


def _yaw_to_quaternion(yaw: float) -> np.ndarray:
    """Convert yaw angle to quaternion (w, x, y, z)."""
    half_yaw = yaw / 2
    return np.array([
        np.cos(half_yaw),  # w
        0,                  # x
        0,                  # y
        np.sin(half_yaw)   # z
    ])


def _quaternion_to_yaw(quat: np.ndarray) -> float:
    """Convert quaternion (w, x, y, z) to yaw angle."""
    w, x, y, z = quat
    return 2 * np.arctan2(z, w)


def import_from_nuscenes(nuscenes_dir: str) -> Dict[str, FrameAnnotation]:
    """Import annotations from nuScenes format.

    Args:
        nuscenes_dir: Directory containing nuScenes JSON files

    Returns:
        Dict mapping frame_id to FrameAnnotation
    """
    from ...annotation import Box3D

    nuscenes_path = Path(nuscenes_dir)

    # Load data
    with open(nuscenes_path / "category.json", 'r') as f:
        categories = json.load(f)

    with open(nuscenes_path / "sample.json", 'r') as f:
        samples = json.load(f)

    with open(nuscenes_path / "sample_annotation.json", 'r') as f:
        sample_annotations = json.load(f)

    # Build mappings
    token_to_category = {cat["token"]: cat["name"] for cat in categories}
    token_to_sample = {sample["token"]: sample for sample in samples}

    # Group annotations by sample
    sample_ann_map = {}
    for ann in sample_annotations:
        sample_token = ann["sample_token"]
        if sample_token not in sample_ann_map:
            sample_ann_map[sample_token] = []
        sample_ann_map[sample_token].append(ann)

    # Convert to our format
    annotations = {}

    for sample_token, sample in token_to_sample.items():
        # Extract frame ID from filename
        filename = sample.get("filename", "")
        frame_id = Path(filename).stem

        annotation = FrameAnnotation(frame_id=frame_id)

        if sample_token in sample_ann_map:
            for ann in sample_ann_map[sample_token]:
                # Get class name
                cat_token = ann["category_token"]
                class_name = token_to_category.get(cat_token, "pedestrian")

                # Map to our classes if needed
                if class_name not in CLASSES:
                    class_name = "pedestrian"

                # Convert size from nuScenes (w, l, h) to our format (l, w, h)
                size = ann["size"]
                dimensions = np.array([size[1], size[0], size[2]])

                # Convert quaternion to yaw
                quat = np.array(ann["rotation"])
                yaw = _quaternion_to_yaw(quat)

                box_3d = Box3D(
                    center=np.array(ann["translation"]),
                    dimensions=dimensions,
                    rotation=np.array([0, 0, yaw])
                )

                # Convert visibility to occlusion
                vis_token = ann.get("visibility_token", "3")
                try:
                    visibility = int(vis_token)
                    occlusion = 3 - visibility
                except ValueError:
                    occlusion = 0

                obj = ObjectAnnotation(
                    object_id="",
                    class_name=class_name,
                    box_3d=box_3d,
                    track_id=ann.get("instance_token"),
                    occlusion=occlusion
                )

                annotation.add_object(obj)

        annotations[frame_id] = annotation

    return annotations
