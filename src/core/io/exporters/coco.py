"""Export annotations to COCO format."""

import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

from ...annotation import FrameAnnotation, ObjectAnnotation, CLASSES


def export_to_coco(annotations: Dict[str, FrameAnnotation],
                   output_file: str,
                   image_dir: str,
                   camera_id: int = 0) -> None:
    """Export annotations to COCO format JSON.

    Args:
        annotations: Dict mapping frame_id to FrameAnnotation
        output_file: Output JSON file path
        image_dir: Directory containing images (for image info)
        camera_id: Camera ID to use for 2D boxes
    """
    # Build COCO structure
    coco_data = {
        "info": {
            "description": "Wheelchair Navigation Dataset",
            "version": "1.0",
            "year": datetime.now().year,
            "date_created": datetime.now().isoformat()
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }

    # Add categories
    for idx, class_name in enumerate(CLASSES):
        coco_data["categories"].append({
            "id": idx,
            "name": class_name,
            "supercategory": "object"
        })

    image_dir_path = Path(image_dir)
    annotation_id = 1

    # Process each frame
    for img_id, (frame_id, annotation) in enumerate(sorted(annotations.items()), start=1):
        # Find image file
        img_path = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = image_dir_path / f"{frame_id}{ext}"
            if candidate.exists():
                img_path = candidate
                break

        # Image info
        if img_path:
            import cv2
            img = cv2.imread(str(img_path))
            if img is not None:
                h, w = img.shape[:2]
            else:
                w, h = 1280, 720  # Default
        else:
            w, h = 1280, 720

        coco_data["images"].append({
            "id": img_id,
            "file_name": f"{frame_id}.jpg",
            "width": w,
            "height": h
        })

        # Process objects
        cam_key = str(camera_id)
        for obj in annotation.objects:
            if cam_key not in obj.box_2d:
                continue

            box_2d = obj.box_2d[cam_key]
            if not box_2d.visible or box_2d.bbox is None:
                continue

            bbox = box_2d.bbox
            x, y = bbox[0], bbox[1]
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]

            # Skip invalid boxes
            if width <= 0 or height <= 0:
                continue

            coco_data["annotations"].append({
                "id": annotation_id,
                "image_id": img_id,
                "category_id": CLASSES.index(obj.class_name) if obj.class_name in CLASSES else 0,
                "bbox": [x, y, width, height],
                "area": width * height,
                "iscrowd": 0,
                "attributes": {
                    "track_id": obj.track_id,
                    "occlusion": obj.occlusion,
                    "truncated": box_2d.truncated,
                    "box_3d": obj.box_3d.to_dict() if obj.box_3d else None
                }
            })
            annotation_id += 1

    # Write output
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(coco_data, f, indent=2)


def import_from_coco(coco_file: str) -> Dict[str, FrameAnnotation]:
    """Import annotations from COCO format.

    Args:
        coco_file: Path to COCO JSON file

    Returns:
        Dict mapping frame_id to FrameAnnotation
    """
    from ...annotation import Box3D, Box2D
    import numpy as np

    with open(coco_file, 'r') as f:
        coco_data = json.load(f)

    # Build mappings
    id_to_category = {cat["id"]: cat["name"] for cat in coco_data["categories"]}
    id_to_image = {img["id"]: img for img in coco_data["images"]}

    # Group annotations by image
    image_annotations = {}
    for ann in coco_data["annotations"]:
        img_id = ann["image_id"]
        if img_id not in image_annotations:
            image_annotations[img_id] = []
        image_annotations[img_id].append(ann)

    # Convert to our format
    annotations = {}

    for img_id, img_info in id_to_image.items():
        frame_id = Path(img_info["file_name"]).stem
        annotation = FrameAnnotation(frame_id=frame_id)

        if img_id in image_annotations:
            for ann in image_annotations[img_id]:
                # Get class name
                cat_id = ann["category_id"]
                class_name = id_to_category.get(cat_id, "pedestrian")

                # Map to our classes
                if class_name not in CLASSES:
                    class_name = "pedestrian"  # Default

                # Convert COCO bbox (x, y, w, h) to our format (x1, y1, x2, y2)
                bbox = ann["bbox"]
                bbox_2d = np.array([
                    bbox[0], bbox[1],
                    bbox[0] + bbox[2], bbox[1] + bbox[3]
                ])

                # Get attributes if available
                attrs = ann.get("attributes", {})
                track_id = attrs.get("track_id")
                occlusion = attrs.get("occlusion", 0)
                truncated = attrs.get("truncated", False)

                # Get 3D box if available
                box_3d_data = attrs.get("box_3d")
                if box_3d_data:
                    box_3d = Box3D.from_dict(box_3d_data)
                else:
                    # Create default box
                    box_3d = Box3D(
                        center=np.array([0, 0, 1]),
                        dimensions=np.array([0.6, 0.6, 1.8]),
                        rotation=np.array([0, 0, 0])
                    )

                obj = ObjectAnnotation(
                    object_id="",
                    class_name=class_name,
                    box_3d=box_3d,
                    box_2d={"0": Box2D(
                        bbox=bbox_2d,
                        visible=True,
                        truncated=truncated,
                        projected_from_3d=False
                    )},
                    track_id=track_id,
                    occlusion=occlusion
                )

                annotation.add_object(obj)

        annotations[frame_id] = annotation

    return annotations
