#!/usr/bin/env python3
"""Create synthetic KITTI sample using real calibration data.

This creates a small sample dataset with:
- Real KITTI calibration from the first few frames
- Synthetic point clouds with realistic car-sized objects
- Placeholder images (or download sample images)
"""

import os
import sys
import json
import numpy as np
from pathlib import Path


def parse_kitti_calib(calib_path: str) -> dict:
    """Parse KITTI calibration file."""
    calib = {}
    with open(calib_path, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.strip().split(':', 1)
            calib[key] = np.array([float(x) for x in value.split()])

    # Parse P2 (left color camera) - 3x4 projection matrix
    P2 = calib.get('P2', np.zeros(12)).reshape(3, 4)
    K = P2[:3, :3]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Velodyne to camera transform
    Tr_velo_to_cam = calib.get('Tr_velo_to_cam', np.eye(12)[:12]).reshape(3, 4)
    R_velo_cam = Tr_velo_to_cam[:3, :3]
    t_velo_cam = Tr_velo_to_cam[:3, 3]

    # Rectification matrix
    R0_rect = calib.get('R0_rect', np.eye(9)).reshape(3, 3)

    # Full extrinsic
    extrinsic_3x4 = R0_rect @ Tr_velo_to_cam
    extrinsic = np.eye(4)
    extrinsic[:3, :] = extrinsic_3x4

    return {
        'P2': P2.tolist(),
        'intrinsic': K.tolist(),
        'extrinsic': extrinsic.tolist(),
        'rotation': (R0_rect @ R_velo_cam).tolist(),
        'translation': (R0_rect @ t_velo_cam).tolist(),
        'fx': float(fx),
        'fy': float(fy),
        'cx': float(cx),
        'cy': float(cy),
        'width': 1242,
        'height': 375,
    }


def create_synthetic_point_cloud(num_points=50000):
    """Create synthetic point cloud with ground and objects."""
    points = []

    # Ground plane (-40 to 40 in X, -20 to 20 in Y, Z near 0)
    ground_x = np.random.uniform(-30, 70, 20000)
    ground_y = np.random.uniform(-20, 20, 20000)
    ground_z = np.random.uniform(-1.8, -1.5, 20000)  # Ground level
    ground = np.column_stack([ground_x, ground_y, ground_z])
    points.append(ground)

    # Add some "cars" at different positions
    car_positions = [
        (10, 0, 0),    # Car directly ahead
        (15, 5, 0),    # Car ahead-left
        (20, -3, 0),   # Car ahead-right
        (8, -6, 0),    # Car close right
    ]

    for cx, cy, cz in car_positions:
        # Car-sized box point cloud
        # Length ~4.5m, Width ~1.8m, Height ~1.5m
        car_x = np.random.uniform(cx - 2.25, cx + 2.25, 2000)
        car_y = np.random.uniform(cy - 0.9, cy + 0.9, 2000)
        car_z = np.random.uniform(-1.5, 0, 2000)  # Car from ground to ~1.5m high
        car = np.column_stack([car_x, car_y, car_z])
        points.append(car)

    # Add some "pedestrians"
    ped_positions = [
        (5, 4, 0),
        (12, -8, 0),
    ]

    for px, py, pz in ped_positions:
        ped_x = np.random.uniform(px - 0.3, px + 0.3, 500)
        ped_y = np.random.uniform(py - 0.3, py + 0.3, 500)
        ped_z = np.random.uniform(-1.5, 0.2, 500)
        ped = np.column_stack([ped_x, ped_y, ped_z])
        points.append(ped)

    # Combine all points
    all_points = np.vstack(points)

    # Add some noise
    noise = np.random.normal(0, 0.02, all_points.shape)
    all_points += noise

    return all_points.astype(np.float32)


def save_pcd(points: np.ndarray, path: str):
    """Save points as PCD file."""
    num_points = len(points)
    header = f"""# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH {num_points}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {num_points}
DATA ascii
"""
    with open(path, 'w') as f:
        f.write(header)
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")


def create_placeholder_image(path: str, width=1242, height=375):
    """Create a simple placeholder image."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        # If PIL not available, create empty file
        with open(path, 'wb') as f:
            # Minimal PNG header for a gray image
            pass
        return

    # Create gradient background (sky to road)
    img = Image.new('RGB', (width, height))
    draw = ImageDraw.Draw(img)

    # Sky gradient (top)
    for y in range(height // 2):
        r = 100 + y // 2
        g = 150 + y // 3
        b = 200
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Ground gradient (bottom)
    for y in range(height // 2, height):
        gray = 80 + (y - height // 2) // 4
        draw.line([(0, y), (width, y)], fill=(gray, gray + 10, gray))

    # Draw some rectangles to simulate objects
    # Car ahead
    draw.rectangle([550, 200, 700, 280], outline=(50, 50, 200), width=2)
    # Car left
    draw.rectangle([300, 210, 420, 270], outline=(50, 50, 200), width=2)
    # Car right
    draw.rectangle([800, 215, 900, 265], outline=(50, 50, 200), width=2)

    # Pedestrian left
    draw.rectangle([200, 190, 230, 280], outline=(200, 50, 50), width=2)

    # Add text label
    draw.text((10, 10), f"KITTI Sample Frame", fill=(255, 255, 255))

    img.save(path)


def create_kitti_sample(kitti_calib_dir: str, output_dir: str, num_frames: int = 10):
    """Create KITTI sample dataset."""
    kitti_calib_dir = Path(kitti_calib_dir)
    output_dir = Path(output_dir)

    # Create output directories
    cameras_out = output_dir / "cameras" / "camera_0"
    lidar_out = output_dir / "lidar"
    calib_out = output_dir / "calibration"

    for d in [cameras_out, lidar_out, calib_out]:
        d.mkdir(parents=True, exist_ok=True)

    # Get calibration files
    calib_files = sorted(kitti_calib_dir.glob("*.txt"))[:num_frames]

    if not calib_files:
        print(f"No calibration files found in {kitti_calib_dir}")
        return False

    print(f"Found {len(calib_files)} calibration files")

    all_calib = {}

    for i, calib_file in enumerate(calib_files):
        frame_id = f"{i:06d}"
        print(f"Creating frame {frame_id}...")

        # Parse calibration (use first frame's calib for our JSON)
        if i == 0:
            calib_data = parse_kitti_calib(str(calib_file))
            all_calib[0] = calib_data

        # Create synthetic point cloud
        points = create_synthetic_point_cloud()
        pcd_path = lidar_out / f"{frame_id}.pcd"
        save_pcd(points, str(pcd_path))

        # Create placeholder image
        img_path = cameras_out / f"{frame_id}.png"
        create_placeholder_image(str(img_path))

    # Save calibration
    with open(calib_out / "calibration.json", 'w') as f:
        json.dump(all_calib, f, indent=2)
    print(f"Saved calibration to {calib_out / 'calibration.json'}")

    # Create project config
    config = {
        "name": "kitti_sample",
        "dataset_type": "kitti",
        "num_cameras": 1,
        "camera_names": ["FRONT"],
        "frame_count": len(calib_files),
        "has_calibration": True,
        "lidar_format": "pcd"
    }

    with open(output_dir / "project.json", 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\nProject created: {output_dir}")
    print(f"Frames: {len(calib_files)}")
    print(f"Run: python main.py --project {output_dir}")
    return True


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Create KITTI sample dataset")
    parser.add_argument("--calib", type=str, required=True, help="Path to KITTI calibration directory")
    parser.add_argument("--output", type=str, default="kitti_sample_project", help="Output project directory")
    parser.add_argument("--frames", type=int, default=10, help="Number of frames to create")

    args = parser.parse_args()

    create_kitti_sample(args.calib, args.output, args.frames)


if __name__ == "__main__":
    main()
