#!/usr/bin/env python3
"""Download real KITTI sample data (images + point clouds + calibration).

Downloads a small subset of the KITTI 3D Object Detection dataset.
"""

import os
import sys
import json
import urllib.request
import zipfile
import shutil
import numpy as np
from pathlib import Path


def download_file(url, dest_path, desc="Downloading"):
    """Download file with progress."""
    print(f"{desc}: {url}")
    try:
        urllib.request.urlretrieve(url, dest_path)
        print(f"  Saved to: {dest_path}")
        return True
    except Exception as e:
        print(f"  Error: {e}")
        return False


def parse_kitti_calib(calib_path: str) -> dict:
    """Parse KITTI calibration file."""
    calib = {}
    with open(calib_path, 'r') as f:
        for line in f:
            if ':' not in line:
                continue
            key, value = line.strip().split(':', 1)
            calib[key] = np.array([float(x) for x in value.split()])

    P2 = calib.get('P2', np.zeros(12)).reshape(3, 4)
    K = P2[:3, :3]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    Tr_velo_to_cam = calib.get('Tr_velo_to_cam', np.eye(12)[:12]).reshape(3, 4)
    R_velo_cam = Tr_velo_to_cam[:3, :3]
    t_velo_cam = Tr_velo_to_cam[:3, 3]

    R0_rect = calib.get('R0_rect', np.eye(9)).reshape(3, 3)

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


def convert_bin_to_pcd(bin_path: str, pcd_path: str):
    """Convert KITTI .bin to .pcd format."""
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


def setup_kitti_from_download(kitti_extract_path: Path, output_dir: Path, max_frames: int = 20):
    """Setup KITTI project from extracted download."""

    # KITTI structure after extraction
    image_dir = kitti_extract_path / "training" / "image_2"
    velodyne_dir = kitti_extract_path / "training" / "velodyne"
    calib_dir = kitti_extract_path / "training" / "calib"

    # Create output directories
    cameras_out = output_dir / "cameras" / "camera_0"
    lidar_out = output_dir / "lidar"
    calib_out = output_dir / "calibration"

    for d in [cameras_out, lidar_out, calib_out]:
        d.mkdir(parents=True, exist_ok=True)

    # Get frame list
    if image_dir.exists():
        frames = sorted([f.stem for f in image_dir.glob("*.png")])[:max_frames]
    else:
        print(f"Image directory not found: {image_dir}")
        return False

    print(f"Processing {len(frames)} frames...")

    all_calib = {}

    for i, frame_id in enumerate(frames):
        out_id = f"{i:06d}"
        print(f"  Frame {i+1}/{len(frames)}: {frame_id} -> {out_id}")

        # Copy image
        img_src = image_dir / f"{frame_id}.png"
        img_dst = cameras_out / f"{out_id}.png"
        if img_src.exists():
            shutil.copy(img_src, img_dst)

        # Convert point cloud
        bin_src = velodyne_dir / f"{frame_id}.bin"
        pcd_dst = lidar_out / f"{out_id}.pcd"
        if bin_src.exists():
            convert_bin_to_pcd(str(bin_src), str(pcd_dst))

        # Parse calibration (use first frame's calib)
        if i == 0:
            calib_src = calib_dir / f"{frame_id}.txt"
            if calib_src.exists():
                calib_data = parse_kitti_calib(str(calib_src))
                all_calib[0] = calib_data

    # Save calibration
    if all_calib:
        with open(calib_out / "calibration.json", 'w') as f:
            json.dump(all_calib, f, indent=2)
        print(f"Saved calibration to {calib_out / 'calibration.json'}")

    # Create project config
    config = {
        "name": "kitti_real",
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
    return True


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description="Download and setup KITTI sample")
    parser.add_argument("--kitti-path", type=str, help="Path to extracted KITTI data")
    parser.add_argument("--output", type=str, default="kitti_project", help="Output directory")
    parser.add_argument("--max-frames", type=int, default=20, help="Max frames to process")

    args = parser.parse_args()

    if args.kitti_path:
        setup_kitti_from_download(Path(args.kitti_path), Path(args.output), args.max_frames)
    else:
        print("""
=== KITTI Dataset Download Instructions ===

KITTI requires manual download from:
https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d

Download these files:
1. Left color images: data_object_image_2.zip (12 GB)
2. Velodyne point clouds: data_object_velodyne.zip (29 GB)
3. Camera calibration: data_object_calib.zip (16 MB) [already downloaded]

After downloading, extract all to the same folder:
  kitti/
    training/
      image_2/     <- from data_object_image_2.zip
      velodyne/    <- from data_object_velodyne.zip
      calib/       <- from data_object_calib.zip

Then run:
  python download_kitti_sample.py --kitti-path path/to/kitti --output kitti_project
""")


if __name__ == "__main__":
    main()
