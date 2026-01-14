#!/usr/bin/env python3
"""Download and setup KITTI dataset for annotation studio.

KITTI dataset has:
- Front-facing stereo cameras (left color, right color)
- Velodyne LiDAR point clouds
- Calibration files with exact camera matrices

Download links (free, no registration):
- https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d

Required downloads:
1. Left color images: data_object_image_2.zip (12 GB)
2. Velodyne point clouds: data_object_velodyne.zip (29 GB)
3. Camera calibration: data_object_calib.zip (16 MB)
4. Training labels (optional): data_object_label_2.zip (5 MB)

For quick testing, you can use just a few frames manually.
"""

import os
import sys
import json
import zipfile
import numpy as np
from pathlib import Path
import urllib.request


def parse_kitti_calib(calib_path: str) -> dict:
    """Parse KITTI calibration file.

    KITTI calib.txt contains:
    - P0, P1, P2, P3: 3x4 camera projection matrices
    - R0_rect: 3x3 rectification rotation
    - Tr_velo_to_cam: 3x4 transform from Velodyne to camera
    - Tr_imu_to_velo: 3x4 transform from IMU to Velodyne

    For 2D-to-3D projection, we use P2 (left color camera).
    """
    calib = {}
    with open(calib_path, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.strip().split(':', 1)
            calib[key] = np.array([float(x) for x in value.split()])

    # Parse P2 (left color camera) - 3x4 projection matrix
    P2 = calib.get('P2', np.zeros(12)).reshape(3, 4)

    # Extract intrinsic from P2
    # P2 = K @ [R|t], for rectified images R=I
    # P2[:3,:3] gives us K (intrinsic matrix)
    K = P2[:3, :3]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # Velodyne to camera transform
    Tr_velo_to_cam = calib.get('Tr_velo_to_cam', np.eye(12)[:12]).reshape(3, 4)
    R_velo_cam = Tr_velo_to_cam[:3, :3]
    t_velo_cam = Tr_velo_to_cam[:3, 3]

    # Rectification matrix
    R0_rect = calib.get('R0_rect', np.eye(9)).reshape(3, 3)

    # Full extrinsic: camera to world (Velodyne frame)
    # Point in camera = R0_rect @ Tr_velo_to_cam @ Point in Velodyne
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
        'width': 1242,  # KITTI image width
        'height': 375,  # KITTI image height
    }


def convert_kitti_bin_to_pcd(bin_path: str, pcd_path: str):
    """Convert KITTI Velodyne .bin to .pcd format."""
    # KITTI bin format: N x 4 (x, y, z, reflectance)
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)

    num_points = len(points)
    header = f"""# .PCD v0.7 - Point Cloud Data file format
VERSION 0.7
FIELDS x y z intensity
SIZE 4 4 4 4
TYPE F F F F
COUNT 1 1 1 1
WIDTH {num_points}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {num_points}
DATA ascii
"""

    with open(pcd_path, 'w') as f:
        f.write(header)
        for p in points:
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {p[3]:.6f}\n")


def setup_kitti_project(kitti_path: str, output_dir: str, max_frames: int = 50):
    """Setup KITTI data as annotation studio project."""
    kitti_path = Path(kitti_path)
    output_dir = Path(output_dir)

    # Expected KITTI structure after extraction:
    # kitti_path/
    #   training/
    #     image_2/  (left color images)
    #     velodyne/ (point clouds)
    #     calib/    (calibration)
    #     label_2/  (optional labels)

    image_dir = kitti_path / "training" / "image_2"
    velodyne_dir = kitti_path / "training" / "velodyne"
    calib_dir = kitti_path / "training" / "calib"

    if not image_dir.exists():
        print(f"Image directory not found: {image_dir}")
        print("\nExpected KITTI structure:")
        print("  kitti_path/training/image_2/*.png")
        print("  kitti_path/training/velodyne/*.bin")
        print("  kitti_path/training/calib/*.txt")
        return False

    # Create output directories
    cameras_out = output_dir / "cameras" / "camera_0"
    lidar_out = output_dir / "lidar"
    calib_out = output_dir / "calibration"

    for d in [cameras_out, lidar_out, calib_out]:
        d.mkdir(parents=True, exist_ok=True)

    # Get frame list
    frames = sorted([f.stem for f in image_dir.glob("*.png")])[:max_frames]
    print(f"Found {len(frames)} frames (processing up to {max_frames})")

    all_calib = {}

    for i, frame_id in enumerate(frames):
        print(f"Processing frame {i+1}/{len(frames)}: {frame_id}")

        # Output frame ID (zero-padded 6 digits)
        out_id = f"{i:06d}"

        # Copy image
        img_src = image_dir / f"{frame_id}.png"
        img_dst = cameras_out / f"{out_id}.png"
        if img_src.exists():
            import shutil
            shutil.copy(img_src, img_dst)

        # Convert point cloud
        bin_src = velodyne_dir / f"{frame_id}.bin"
        pcd_dst = lidar_out / f"{out_id}.pcd"
        if bin_src.exists():
            convert_kitti_bin_to_pcd(str(bin_src), str(pcd_dst))

        # Parse calibration (use first frame's calib for all)
        if i == 0:
            calib_src = calib_dir / f"{frame_id}.txt"
            if calib_src.exists():
                calib_data = parse_kitti_calib(str(calib_src))
                all_calib[0] = calib_data  # Camera 0 = left color

    # Save calibration
    if all_calib:
        with open(calib_out / "calibration.json", 'w') as f:
            json.dump(all_calib, f, indent=2)
        print(f"Saved calibration to {calib_out / 'calibration.json'}")

    # Create project config
    config = {
        "name": "kitti_project",
        "dataset_type": "kitti",
        "num_cameras": 1,
        "camera_names": ["FRONT"],
        "frame_count": len(frames),
        "has_calibration": True,
        "lidar_format": "pcd"
    }

    with open(output_dir / "project.json", 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\nProject created: {output_dir}")
    print(f"Frames: {len(frames)}")
    print(f"Run: python main.py --project {output_dir}")
    return True


def download_sample():
    """Instructions for downloading KITTI sample."""
    print("""
=== KITTI Dataset Download ===

KITTI is free but requires manual download from:
https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d

Required files:
1. Left color images (12 GB): data_object_image_2.zip
2. Velodyne point clouds (29 GB): data_object_velodyne.zip
3. Camera calibration (16 MB): data_object_calib.zip

For quick testing, download just:
- data_object_calib.zip (16 MB)
- First few frames manually

After downloading, extract to a folder:
  kitti/
    training/
      image_2/
      velodyne/
      calib/

Then run:
  python download_kitti.py --setup path/to/kitti --output kitti_project
""")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Setup KITTI dataset")
    parser.add_argument("--setup", type=str, help="Path to extracted KITTI data")
    parser.add_argument("--output", type=str, default="kitti_project", help="Output project directory")
    parser.add_argument("--max-frames", type=int, default=50, help="Max frames to process")
    parser.add_argument("--download", action="store_true", help="Show download instructions")

    args = parser.parse_args()

    if args.download or (not args.setup):
        download_sample()
        return

    if args.setup:
        setup_kitti_project(args.setup, args.output, args.max_frames)


if __name__ == "__main__":
    main()
