#!/usr/bin/env python3
"""Download and extract Waymo Open Dataset for annotation studio.

Requirements:
1. Accept terms at: https://waymo.com/open/terms/
2. Install: pip install tensorflow waymo-open-dataset-tf-2-11-0
3. GCloud auth: gcloud auth application-default login

Waymo cameras:
- FRONT (0): Forward-facing
- FRONT_LEFT (1): 45 degrees left
- FRONT_RIGHT (2): 45 degrees right
- SIDE_LEFT (3): 90 degrees left
- SIDE_RIGHT (4): 90 degrees right
"""

import os
import sys
import json
import numpy as np
from pathlib import Path

# Check dependencies
try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    print("ERROR: TensorFlow not installed")
    print("Run: pip install tensorflow")
    sys.exit(1)

try:
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.utils import frame_utils
    print("Waymo Open Dataset package found")
except ImportError:
    print("ERROR: waymo-open-dataset not installed")
    print("Run: pip install waymo-open-dataset-tf-2-11-0")
    sys.exit(1)


CAMERA_NAMES = {
    1: "FRONT",
    2: "FRONT_LEFT",
    3: "FRONT_RIGHT",
    4: "SIDE_LEFT",
    5: "SIDE_RIGHT"
}

# Map Waymo camera IDs to our 4-camera layout
WAYMO_TO_OUR_CAMERA = {
    1: None,  # FRONT - skip (we use 4-camera layout)
    2: 0,     # FRONT_LEFT -> camera 0
    3: 1,     # FRONT_RIGHT -> camera 1
    4: 2,     # SIDE_LEFT -> camera 2 (back-left position)
    5: 3,     # SIDE_RIGHT -> camera 3 (back-right position)
}


def extract_calibration(camera_calibration):
    """Extract camera calibration matrices from Waymo format."""
    # Intrinsic parameters [fx, fy, cx, cy, k1, k2, p1, p2, k3]
    intrinsic = np.array(camera_calibration.intrinsic)
    fx, fy, cx, cy = intrinsic[0], intrinsic[1], intrinsic[2], intrinsic[3]

    # Intrinsic matrix K
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])

    # Extrinsic: 4x4 transformation from vehicle to camera
    extrinsic = np.array(camera_calibration.extrinsic.transform).reshape(4, 4)

    # Rotation and translation
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]

    return {
        "intrinsic": K.tolist(),
        "extrinsic": extrinsic.tolist(),
        "rotation": R.tolist(),
        "translation": t.tolist(),
        "width": camera_calibration.width,
        "height": camera_calibration.height,
        "fx": fx, "fy": fy, "cx": cx, "cy": cy
    }


def process_tfrecord(tfrecord_path: str, output_dir: Path, max_frames: int = 50):
    """Process a single TFRecord file and extract frames."""

    print(f"Processing: {tfrecord_path}")

    # Create output directories
    cameras_dir = output_dir / "cameras"
    lidar_dir = output_dir / "lidar"
    calib_dir = output_dir / "calibration"

    for d in [cameras_dir, lidar_dir, calib_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Create camera subdirs
    for cam_id in range(4):
        (cameras_dir / f"camera_{cam_id}").mkdir(exist_ok=True)

    dataset = tf.data.TFRecordDataset(tfrecord_path, compression_type='')

    frame_count = 0
    calibration_saved = False

    for data in dataset:
        if frame_count >= max_frames:
            break

        frame = dataset_pb2.Frame()
        frame.ParseFromString(bytearray(data.numpy()))

        frame_id = f"{frame_count:06d}"
        print(f"  Frame {frame_id}...")

        # Save calibration (once per sequence)
        if not calibration_saved:
            all_calib = {}
            for camera_calib in frame.context.camera_calibrations:
                waymo_cam_id = camera_calib.name
                our_cam_id = WAYMO_TO_OUR_CAMERA.get(waymo_cam_id)
                if our_cam_id is not None:
                    all_calib[our_cam_id] = extract_calibration(camera_calib)
                    all_calib[our_cam_id]["waymo_name"] = CAMERA_NAMES.get(waymo_cam_id, "UNKNOWN")

            calib_file = calib_dir / "calibration.json"
            with open(calib_file, 'w') as f:
                json.dump(all_calib, f, indent=2)
            print(f"  Saved calibration to {calib_file}")
            calibration_saved = True

        # Save camera images
        for image in frame.images:
            waymo_cam_id = image.name
            our_cam_id = WAYMO_TO_OUR_CAMERA.get(waymo_cam_id)
            if our_cam_id is not None:
                img_path = cameras_dir / f"camera_{our_cam_id}" / f"{frame_id}.jpg"
                with open(img_path, 'wb') as f:
                    f.write(image.image)

        # Save LiDAR point cloud
        range_images, camera_projections, seg_labels, range_image_top_pose = (
            frame_utils.parse_range_image_and_camera_projection(frame)
        )

        points, _ = frame_utils.convert_range_image_to_point_cloud(
            frame, range_images, camera_projections, range_image_top_pose
        )

        # Combine all LiDAR returns
        all_points = np.concatenate(points, axis=0)

        # Save as PCD
        pcd_path = lidar_dir / f"{frame_id}.pcd"
        save_pcd(all_points, pcd_path)

        frame_count += 1

    print(f"Extracted {frame_count} frames")
    return frame_count


def save_pcd(points: np.ndarray, path: Path):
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


def create_project_config(output_dir: Path, num_frames: int):
    """Create project.json for the annotation studio."""
    config = {
        "name": "waymo_project",
        "dataset_type": "waymo",
        "num_cameras": 4,
        "camera_names": ["FRONT_LEFT", "FRONT_RIGHT", "SIDE_LEFT", "SIDE_RIGHT"],
        "frame_count": num_frames,
        "has_calibration": True,
        "lidar_format": "pcd"
    }

    with open(output_dir / "project.json", 'w') as f:
        json.dump(config, f, indent=2)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Download/process Waymo Open Dataset")
    parser.add_argument("--tfrecord", type=str, help="Path to TFRecord file")
    parser.add_argument("--output", type=str, default="waymo_project", help="Output directory")
    parser.add_argument("--max-frames", type=int, default=50, help="Max frames to extract")
    parser.add_argument("--download-sample", action="store_true", help="Download sample segment")

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.download_sample:
        print("\n=== Waymo Sample Download ===")
        print("To download Waymo data:")
        print("1. Go to: https://waymo.com/open/download/")
        print("2. Accept terms of service")
        print("3. Download a segment from 'perception' dataset")
        print("4. Run: python download_waymo.py --tfrecord path/to/segment.tfrecord")
        print("\nAlternatively, use gsutil:")
        print("  gsutil cp gs://waymo_open_dataset_v_1_4_2/individual_files/training/segment-*.tfrecord .")
        return

    if args.tfrecord:
        if not os.path.exists(args.tfrecord):
            print(f"ERROR: TFRecord not found: {args.tfrecord}")
            sys.exit(1)

        num_frames = process_tfrecord(args.tfrecord, output_dir, args.max_frames)
        create_project_config(output_dir, num_frames)

        print(f"\nProject created at: {output_dir}")
        print(f"Run annotation studio with: python main.py --project {output_dir}")
    else:
        print("Usage:")
        print("  python download_waymo.py --tfrecord path/to/segment.tfrecord")
        print("  python download_waymo.py --download-sample  # Show download instructions")


if __name__ == "__main__":
    main()
