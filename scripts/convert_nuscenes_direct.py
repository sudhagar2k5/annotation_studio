#!/usr/bin/env python3
"""Direct conversion of nuScenes data to annotation studio format."""

import os
import sys
import json
import shutil
import numpy as np
from pathlib import Path
from tqdm import tqdm

def convert_lidar_bin_to_pcd(bin_file, pcd_file):
    """Convert nuScenes .pcd.bin LiDAR to .pcd format."""
    points = np.fromfile(str(bin_file), dtype=np.float32).reshape(-1, 5)
    xyz = points[:, :3]

    n_points = len(xyz)
    with open(pcd_file, 'w') as f:
        f.write("# .PCD v0.7 - Point Cloud Data\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z\n")
        f.write("SIZE 4 4 4\n")
        f.write("TYPE F F F\n")
        f.write("COUNT 1 1 1\n")
        f.write(f"WIDTH {n_points}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {n_points}\n")
        f.write("DATA ascii\n")
        for p in xyz:
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\n")

def main():
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    nuscenes_dir = project_dir / "nuscenes_data"
    output_dir = project_dir / "nuscenes_project"

    v1_mini_dir = nuscenes_dir / "v1.0-mini"

    print(f"nuScenes dir: {nuscenes_dir}")
    print(f"Output dir: {output_dir}")

    # Create output dirs
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "lidar").mkdir(exist_ok=True)
    for i in range(4):
        (output_dir / f"camera_{i}").mkdir(exist_ok=True)
    (output_dir / "annotations").mkdir(exist_ok=True)

    # Load nuScenes tables
    print("Loading nuScenes tables...")
    with open(v1_mini_dir / 'sample.json') as f:
        samples_list = json.load(f)
    with open(v1_mini_dir / 'sample_data.json') as f:
        sample_data_list = json.load(f)
    with open(v1_mini_dir / 'sensor.json') as f:
        sensors = {s['token']: s for s in json.load(f)}
    with open(v1_mini_dir / 'calibrated_sensor.json') as f:
        calibrated_sensors = {c['token']: c for c in json.load(f)}

    # Build lookup: sample_token -> {channel: sample_data}
    sample_to_data = {}
    for sd in sample_data_list:
        sample_token = sd['sample_token']
        cal_sensor = calibrated_sensors.get(sd['calibrated_sensor_token'], {})
        sensor = sensors.get(cal_sensor.get('sensor_token', ''), {})
        channel = sensor.get('channel', '')

        if sample_token not in sample_to_data:
            sample_to_data[sample_token] = {}
        sample_to_data[sample_token][channel] = sd

    # Camera mapping
    CAMERA_MAP = {
        "CAM_FRONT_LEFT": 0,
        "CAM_FRONT_RIGHT": 1,
        "CAM_BACK_LEFT": 2,
        "CAM_BACK_RIGHT": 3,
    }

    # Sort samples by timestamp and limit to 50
    samples = sorted(samples_list, key=lambda x: x['timestamp'])[:50]
    print(f"\nProcessing {len(samples)} frames...")

    lidar_converted = 0
    cameras_converted = 0

    for idx, sample in enumerate(tqdm(samples, desc="Converting")):
        frame_id = f"{idx:06d}"
        sample_token = sample['token']
        data_dict = sample_to_data.get(sample_token, {})

        # Process LiDAR
        lidar_entry = data_dict.get('LIDAR_TOP')
        if lidar_entry:
            lidar_file = nuscenes_dir / lidar_entry['filename']
            if lidar_file.exists():
                out_pcd = output_dir / "lidar" / f"{frame_id}.pcd"
                convert_lidar_bin_to_pcd(lidar_file, out_pcd)
                lidar_converted += 1

        # Process cameras
        for cam_channel, cam_idx in CAMERA_MAP.items():
            cam_entry = data_dict.get(cam_channel)
            if cam_entry:
                cam_file = nuscenes_dir / cam_entry['filename']
                if cam_file.exists():
                    dest_file = output_dir / f"camera_{cam_idx}" / f"{frame_id}.jpg"
                    shutil.copy(str(cam_file), str(dest_file))
                    cameras_converted += 1

    # Create config
    config = {
        "project_name": "nuscenes_mini",
        "lidar": {
            "type": "velodyne_hdl32e",
            "frame_id": "lidar"
        },
        "cameras": [
            {"id": 0, "name": "front_left", "intrinsic": {"fx": 1266.0, "fy": 1266.0, "cx": 816.0, "cy": 491.0, "distortion": [0,0,0,0,0]}, "extrinsic": {"rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation": [0,0,0]}, "image_size": [1600, 900]},
            {"id": 1, "name": "front_right", "intrinsic": {"fx": 1266.0, "fy": 1266.0, "cx": 816.0, "cy": 491.0, "distortion": [0,0,0,0,0]}, "extrinsic": {"rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation": [0,0,0]}, "image_size": [1600, 900]},
            {"id": 2, "name": "rear_left", "intrinsic": {"fx": 1266.0, "fy": 1266.0, "cx": 816.0, "cy": 491.0, "distortion": [0,0,0,0,0]}, "extrinsic": {"rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation": [0,0,0]}, "image_size": [1600, 900]},
            {"id": 3, "name": "rear_right", "intrinsic": {"fx": 1266.0, "fy": 1266.0, "cx": 816.0, "cy": 491.0, "distortion": [0,0,0,0,0]}, "extrinsic": {"rotation": [[1,0,0],[0,1,0],[0,0,1]], "translation": [0,0,0]}, "image_size": [1600, 900]}
        ]
    }

    with open(output_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # Count results
    lidar_count = len(list((output_dir / "lidar").glob("*.pcd")))
    cam0_count = len(list((output_dir / "camera_0").glob("*.jpg")))
    cam1_count = len(list((output_dir / "camera_1").glob("*.jpg")))
    cam2_count = len(list((output_dir / "camera_2").glob("*.jpg")))
    cam3_count = len(list((output_dir / "camera_3").glob("*.jpg")))

    print(f"\n=== Conversion Complete ===")
    print(f"LiDAR frames: {lidar_count}")
    print(f"Camera_0 (front-left): {cam0_count}")
    print(f"Camera_1 (front-right): {cam1_count}")
    print(f"Camera_2 (rear-left): {cam2_count}")
    print(f"Camera_3 (rear-right): {cam3_count}")
    print(f"Output: {output_dir}")
    print(f"\nRun annotation studio with:")
    print(f"  python main.py --project {output_dir}")

if __name__ == "__main__":
    main()
