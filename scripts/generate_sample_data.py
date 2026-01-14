#!/usr/bin/env python3
"""Generate synthetic sample data for testing the annotation tool."""

import sys
import numpy as np
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def generate_sample_pcd(output_path: str, num_points: int = 10000):
    """Generate a synthetic point cloud.

    Creates a ground plane with some random objects.
    """
    from src.core.io.pcd_loader import save_pcd

    points = []

    # Ground plane (XY plane at z=0)
    ground_points = np.random.uniform([-20, -20, -0.1], [20, 20, 0.1], (num_points // 2, 3))
    points.append(ground_points)

    # Some vertical structures (walls, poles)
    for _ in range(5):
        x = np.random.uniform(-15, 15)
        y = np.random.uniform(-15, 15)
        height = np.random.uniform(1, 3)
        n = 200

        # Vertical line of points
        wall_points = np.zeros((n, 3))
        wall_points[:, 0] = x + np.random.normal(0, 0.05, n)
        wall_points[:, 1] = y + np.random.normal(0, 0.05, n)
        wall_points[:, 2] = np.random.uniform(0, height, n)
        points.append(wall_points)

    # Some scattered points (noise, objects)
    scatter_points = np.random.uniform([-20, -20, 0], [20, 20, 3], (num_points // 4, 3))
    points.append(scatter_points)

    # Combine all points
    all_points = np.vstack(points).astype(np.float32)

    # Generate colors based on height
    colors = np.zeros((len(all_points), 3), dtype=np.float32)
    z_normalized = np.clip((all_points[:, 2] + 0.5) / 3.5, 0, 1)
    colors[:, 0] = z_normalized  # Red
    colors[:, 1] = 1 - np.abs(2 * z_normalized - 1)  # Green
    colors[:, 2] = 1 - z_normalized  # Blue

    save_pcd(output_path, all_points, colors)
    print(f"Generated PCD with {len(all_points)} points: {output_path}")


def generate_sample_image(output_path: str, width: int = 1280, height: int = 720,
                         camera_name: str = ""):
    """Generate a synthetic camera image.

    Creates a simple gradient image with camera name label.
    """
    import cv2

    # Create gradient background
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Horizontal gradient (blue to green)
    for x in range(width):
        t = x / width
        img[:, x, 0] = int(100 * (1 - t))  # Blue
        img[:, x, 1] = int(100 * t)         # Green
        img[:, x, 2] = 50                   # Red

    # Add some random shapes to simulate scene
    np.random.seed(hash(camera_name) % 2**31)

    for _ in range(10):
        # Random rectangles
        x1 = np.random.randint(0, width - 100)
        y1 = np.random.randint(0, height - 100)
        x2 = x1 + np.random.randint(50, 200)
        y2 = y1 + np.random.randint(50, 200)
        color = tuple(np.random.randint(50, 200, 3).tolist())
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    # Add camera name text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, camera_name, (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(img, "Sample Data", (10, 60), font, 0.7, (200, 200, 200), 1)

    # Add crosshair at center
    cv2.line(img, (width//2 - 20, height//2), (width//2 + 20, height//2), (255, 255, 255), 1)
    cv2.line(img, (width//2, height//2 - 20), (width//2, height//2 + 20), (255, 255, 255), 1)

    cv2.imwrite(output_path, img)
    print(f"Generated image: {output_path}")


def generate_sample_annotation(output_path: str, frame_id: str):
    """Generate a sample annotation file."""
    import json
    import uuid
    from datetime import datetime

    # Create some sample objects
    objects = [
        {
            "object_id": str(uuid.uuid4()),
            "class": "pedestrian",
            "track_id": "T001",
            "box_3d": {
                "center": [5.0, 2.0, 0.9],
                "dimensions": [0.6, 0.6, 1.8],
                "rotation": [0, 0, 0.5]
            },
            "box_2d": {
                "0": {"bbox": [400, 200, 500, 450], "visible": True, "truncated": False, "projected_from_3d": True},
                "1": {"bbox": [600, 210, 700, 440], "visible": True, "truncated": False, "projected_from_3d": True},
                "2": {"bbox": None, "visible": False, "truncated": False, "projected_from_3d": True},
                "3": {"bbox": None, "visible": False, "truncated": False, "projected_from_3d": True}
            },
            "occlusion": 0,
            "attributes": {"stationary": False, "sitting": False, "group": False},
            "annotator": "sample_generator",
            "timestamp": datetime.now().isoformat(),
            "notes": "Sample pedestrian"
        },
        {
            "object_id": str(uuid.uuid4()),
            "class": "cyclist",
            "track_id": "T002",
            "box_3d": {
                "center": [-3.0, 4.0, 1.0],
                "dimensions": [1.8, 0.8, 1.7],
                "rotation": [0, 0, -0.3]
            },
            "box_2d": {
                "0": {"bbox": None, "visible": False, "truncated": False, "projected_from_3d": True},
                "1": {"bbox": None, "visible": False, "truncated": False, "projected_from_3d": True},
                "2": {"bbox": [300, 180, 450, 400], "visible": True, "truncated": False, "projected_from_3d": True},
                "3": {"bbox": [500, 190, 650, 410], "visible": True, "truncated": False, "projected_from_3d": True}
            },
            "occlusion": 1,
            "attributes": {"stationary": False, "sitting": False, "group": False},
            "annotator": "sample_generator",
            "timestamp": datetime.now().isoformat(),
            "notes": "Sample cyclist"
        },
        {
            "object_id": str(uuid.uuid4()),
            "class": "bollard",
            "track_id": None,
            "box_3d": {
                "center": [2.0, -1.0, 0.5],
                "dimensions": [0.3, 0.3, 1.0],
                "rotation": [0, 0, 0]
            },
            "box_2d": {
                "0": {"bbox": [700, 300, 750, 500], "visible": True, "truncated": False, "projected_from_3d": True},
                "1": {"bbox": [800, 310, 850, 490], "visible": True, "truncated": False, "projected_from_3d": True},
                "2": {"bbox": None, "visible": False, "truncated": False, "projected_from_3d": True},
                "3": {"bbox": None, "visible": False, "truncated": False, "projected_from_3d": True}
            },
            "occlusion": 0,
            "attributes": {"stationary": True, "sitting": False, "group": False},
            "annotator": "sample_generator",
            "timestamp": datetime.now().isoformat(),
            "notes": "Sample bollard"
        }
    ]

    annotation = {
        "frame_id": frame_id,
        "objects": objects,
        "metadata": {
            "generated": True,
            "timestamp": datetime.now().isoformat()
        }
    }

    with open(output_path, 'w') as f:
        json.dump(annotation, f, indent=2)

    print(f"Generated annotation: {output_path}")


def main():
    """Generate complete sample dataset."""
    # Get project root
    project_root = Path(__file__).parent.parent
    sample_dir = project_root / "sample_data"

    print(f"Generating sample data in: {sample_dir}")

    # Create directories
    (sample_dir / "lidar").mkdir(parents=True, exist_ok=True)
    (sample_dir / "annotations").mkdir(parents=True, exist_ok=True)

    camera_names = ["front_left", "front_right", "rear_left", "rear_right"]
    for i, name in enumerate(camera_names):
        (sample_dir / f"camera_{i}").mkdir(parents=True, exist_ok=True)

    # Generate frames
    num_frames = 5

    for frame_idx in range(num_frames):
        frame_id = f"{frame_idx:06d}"
        print(f"\nGenerating frame {frame_id}...")

        # Generate point cloud
        pcd_path = sample_dir / "lidar" / f"{frame_id}.pcd"
        generate_sample_pcd(str(pcd_path), num_points=5000 + frame_idx * 1000)

        # Generate camera images
        for cam_idx, cam_name in enumerate(camera_names):
            img_path = sample_dir / f"camera_{cam_idx}" / f"{frame_id}.jpg"
            generate_sample_image(str(img_path), camera_name=f"{cam_name} - Frame {frame_idx}")

        # Generate annotation for first frame
        if frame_idx == 0:
            ann_path = sample_dir / "annotations" / f"{frame_id}.json"
            generate_sample_annotation(str(ann_path), frame_id)

    print(f"\nSample data generation complete!")
    print(f"Total frames: {num_frames}")
    print(f"Location: {sample_dir}")


if __name__ == "__main__":
    main()
