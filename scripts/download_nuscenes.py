#!/usr/bin/env python3
"""Download and convert nuScenes mini dataset for annotation studio.

nuScenes mini contains:
- 6 cameras (we'll use 4: front-left, front-right, back-left, back-right)
- LiDAR point clouds
- Calibration data
- 3D annotations with tracking and occlusion
"""

import os
import sys
import json
import shutil
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm
import numpy as np

# nuScenes mini download URL (v1.0)
NUSCENES_MINI_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
NUSCENES_MINI_SIZE = "~4GB"

# Camera mapping: nuScenes → our format
CAMERA_MAP = {
    "CAM_FRONT_LEFT": 0,   # camera_0: front-left
    "CAM_FRONT_RIGHT": 1,  # camera_1: front-right
    "CAM_BACK_LEFT": 2,    # camera_2: rear-left
    "CAM_BACK_RIGHT": 3,   # camera_3: rear-right
}

# Our target classes mapped from nuScenes
CLASS_MAP = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "human.pedestrian.personal_mobility": "pedestrian",
    "human.pedestrian.stroller": "stroller",
    "human.pedestrian.wheelchair": "pedestrian",
    "vehicle.bicycle": "bicycle",
    "vehicle.motorcycle": "cyclist",
    "animal": "dog",
    "movable_object.barrier": "bollard",
    "movable_object.trafficcone": "bollard",
    "static_object.bicycle_rack": "bicycle",
    "movable_object.pushable_pullable": "cart",
}


def download_file(url, dest_path, desc="Downloading"):
    """Download file with progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))

    with open(dest_path, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=desc) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))


def extract_tgz(tgz_path, dest_dir):
    """Extract .tgz file."""
    import tarfile
    print(f"Extracting {tgz_path}...")
    with tarfile.open(tgz_path, 'r:gz') as tar:
        tar.extractall(dest_dir)
    print("Extraction complete.")


def load_nuscenes_tables(nuscenes_dir):
    """Load nuScenes JSON tables."""
    tables = {}
    v1_mini_dir = nuscenes_dir / "v1.0-mini"

    table_names = [
        "scene", "sample", "sample_data", "sample_annotation",
        "ego_pose", "calibrated_sensor", "sensor", "instance",
        "category", "attribute", "visibility", "log", "map"
    ]

    for name in table_names:
        json_path = v1_mini_dir / f"{name}.json"
        if json_path.exists():
            with open(json_path) as f:
                tables[name] = {item['token']: item for item in json.load(f)}

    return tables


def convert_nuscenes_to_project(nuscenes_dir, output_dir, max_frames=50):
    """Convert nuScenes data to annotation studio project format."""

    print(f"Converting nuScenes to project format...")

    # Load tables
    tables = load_nuscenes_tables(nuscenes_dir)

    # Create output directories
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "lidar").mkdir(exist_ok=True)
    (output_dir / "annotations").mkdir(exist_ok=True)
    for i in range(4):
        (output_dir / f"camera_{i}").mkdir(exist_ok=True)

    # Get samples (keyframes)
    samples = list(tables.get('sample', {}).values())
    samples = sorted(samples, key=lambda x: x['timestamp'])[:max_frames]

    print(f"Processing {len(samples)} frames...")

    # Build calibration from first sample
    calibration_data = build_calibration(tables, samples[0] if samples else None, nuscenes_dir)

    frame_count = 0

    for sample in tqdm(samples, desc="Converting frames"):
        frame_id = f"{frame_count:06d}"

        # Get sample data for each sensor
        sample_data_tokens = sample.get('data', {})

        # Process LiDAR
        lidar_token = sample_data_tokens.get('LIDAR_TOP')
        if lidar_token and lidar_token in tables.get('sample_data', {}):
            lidar_data = tables['sample_data'][lidar_token]
            lidar_file = nuscenes_dir / lidar_data['filename']
            if lidar_file.exists():
                convert_lidar_to_pcd(lidar_file, output_dir / "lidar" / f"{frame_id}.pcd")

        # Process cameras
        cameras_found = 0
        for cam_name, cam_idx in CAMERA_MAP.items():
            cam_token = sample_data_tokens.get(cam_name)
            if cam_token and cam_token in tables.get('sample_data', {}):
                cam_data = tables['sample_data'][cam_token]
                cam_file = nuscenes_dir / cam_data['filename']
                if cam_file.exists():
                    dest_file = output_dir / f"camera_{cam_idx}" / f"{frame_id}.jpg"
                    shutil.copy(cam_file, dest_file)
                    cameras_found += 1

        # Process annotations
        annotations = convert_annotations(tables, sample, frame_id)
        ann_path = output_dir / "annotations" / f"{frame_id}.json"
        with open(ann_path, 'w') as f:
            json.dump(annotations, f, indent=2)

        frame_count += 1

    # Save config
    config = {
        "project_name": "nuscenes_mini",
        "lidar": {
            "type": "velodyne_hdl32e",
            "frame_id": "lidar"
        },
        "cameras": calibration_data
    }

    with open(output_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\nConversion complete!")
    print(f"Output: {output_dir}")
    print(f"Frames: {frame_count}")

    return frame_count


def convert_lidar_to_pcd(bin_file, pcd_file):
    """Convert nuScenes .bin LiDAR to .pcd format."""
    # nuScenes LiDAR is stored as float32 with 5 values per point: x, y, z, intensity, ring
    points = np.fromfile(bin_file, dtype=np.float32).reshape(-1, 5)
    xyz = points[:, :3]

    # Write PCD file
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


def build_calibration(tables, sample, nuscenes_dir):
    """Build calibration data from nuScenes."""
    cameras = []

    if not sample:
        # Default calibration if no sample
        for i, name in enumerate(["front_left", "front_right", "rear_left", "rear_right"]):
            cameras.append({
                "id": i,
                "name": name,
                "intrinsic": {
                    "fx": 1266.0, "fy": 1266.0,
                    "cx": 816.0, "cy": 491.0,
                    "distortion": [0, 0, 0, 0, 0]
                },
                "extrinsic": {
                    "rotation": [[1,0,0], [0,1,0], [0,0,1]],
                    "translation": [0, 0, 0]
                },
                "image_size": [1600, 900]
            })
        return cameras

    sample_data_tokens = sample.get('data', {})

    for cam_name, cam_idx in CAMERA_MAP.items():
        cam_token = sample_data_tokens.get(cam_name)

        if cam_token and cam_token in tables.get('sample_data', {}):
            cam_data = tables['sample_data'][cam_token]
            calib_token = cam_data.get('calibrated_sensor_token')

            if calib_token and calib_token in tables.get('calibrated_sensor', {}):
                calib = tables['calibrated_sensor'][calib_token]
                intrinsic = calib.get('camera_intrinsic', [[1266,0,816], [0,1266,491], [0,0,1]])
                rotation = calib.get('rotation', [1,0,0,0])  # quaternion
                translation = calib.get('translation', [0,0,0])

                # Convert quaternion to rotation matrix
                rot_matrix = quaternion_to_rotation_matrix(rotation)

                cameras.append({
                    "id": cam_idx,
                    "name": cam_name.lower().replace("cam_", "").replace("_", "-"),
                    "intrinsic": {
                        "fx": intrinsic[0][0] if isinstance(intrinsic[0], list) else 1266.0,
                        "fy": intrinsic[1][1] if isinstance(intrinsic[1], list) else 1266.0,
                        "cx": intrinsic[0][2] if isinstance(intrinsic[0], list) else 816.0,
                        "cy": intrinsic[1][2] if isinstance(intrinsic[1], list) else 491.0,
                        "distortion": [0, 0, 0, 0, 0]
                    },
                    "extrinsic": {
                        "rotation": rot_matrix,
                        "translation": translation
                    },
                    "image_size": [1600, 900]
                })

    # Sort by camera index
    cameras.sort(key=lambda x: x['id'])
    return cameras


def quaternion_to_rotation_matrix(q):
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = q

    return [
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ]


def convert_annotations(tables, sample, frame_id):
    """Convert nuScenes annotations to our format."""
    from datetime import datetime
    import uuid

    objects = []
    ann_tokens = sample.get('anns', [])

    for ann_token in ann_tokens:
        if ann_token not in tables.get('sample_annotation', {}):
            continue

        ann = tables['sample_annotation'][ann_token]

        # Get category
        instance_token = ann.get('instance_token')
        instance = tables.get('instance', {}).get(instance_token, {})
        category_token = instance.get('category_token')
        category = tables.get('category', {}).get(category_token, {})
        category_name = category.get('name', '')

        # Map to our class
        class_name = None
        for nuscenes_class, our_class in CLASS_MAP.items():
            if nuscenes_class in category_name:
                class_name = our_class
                break

        if not class_name:
            continue  # Skip unmapped classes

        # Get 3D box
        translation = ann.get('translation', [0, 0, 0])
        size = ann.get('size', [1, 1, 1])  # width, length, height
        rotation = ann.get('rotation', [1, 0, 0, 0])  # quaternion

        # Convert quaternion to yaw
        yaw = quaternion_to_yaw(rotation)

        # Visibility / occlusion
        visibility_token = ann.get('visibility_token', '')
        visibility = tables.get('visibility', {}).get(visibility_token, {})
        visibility_level = visibility.get('level', 'v80-100')

        # Map visibility to occlusion (0-3)
        occlusion_map = {
            'v80-100': 0,  # Fully visible
            'v60-80': 1,   # Partly occluded
            'v40-60': 2,   # Largely occluded
            'v0-40': 3,    # Fully occluded
        }
        occlusion = occlusion_map.get(visibility_level, 0)

        # Track ID from instance
        track_id = f"T{instance_token[:8]}" if instance_token else None

        obj = {
            "object_id": str(uuid.uuid4()),
            "class": class_name,
            "track_id": track_id,
            "box_3d": {
                "center": translation,
                "dimensions": [size[1], size[0], size[2]],  # l, w, h
                "rotation": [0, 0, yaw]
            },
            "box_2d": {
                "0": {"bbox": None, "visible": True, "truncated": False, "projected_from_3d": True},
                "1": {"bbox": None, "visible": True, "truncated": False, "projected_from_3d": True},
                "2": {"bbox": None, "visible": True, "truncated": False, "projected_from_3d": True},
                "3": {"bbox": None, "visible": True, "truncated": False, "projected_from_3d": True}
            },
            "occlusion": occlusion,
            "attributes": {
                "stationary": False,
                "sitting": False,
                "group": False
            },
            "annotator": "nuscenes",
            "timestamp": datetime.now().isoformat(),
            "notes": f"From nuScenes: {category_name}"
        }

        objects.append(obj)

    return {
        "frame_id": frame_id,
        "objects": objects,
        "metadata": {
            "source": "nuscenes_mini",
            "timestamp": datetime.now().isoformat()
        }
    }


def quaternion_to_yaw(q):
    """Extract yaw from quaternion [w, x, y, z]."""
    w, x, y, z = q
    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return float(yaw)


def main():
    """Main entry point."""
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent
    data_dir = project_dir / "nuscenes_data"
    output_dir = project_dir / "nuscenes_project"

    print("=" * 60)
    print("nuScenes Mini Dataset Download & Conversion")
    print("=" * 60)
    print(f"\nThis will download ~4GB of data.")
    print(f"Data directory: {data_dir}")
    print(f"Output project: {output_dir}")
    print()

    # Check if already downloaded
    tgz_path = data_dir / "v1.0-mini.tgz"
    nuscenes_dir = data_dir

    if not (nuscenes_dir / "v1.0-mini").exists():
        data_dir.mkdir(parents=True, exist_ok=True)

        if not tgz_path.exists():
            print("Downloading nuScenes mini dataset...")
            print("Note: You may need to register at nuscenes.org for access")
            print()

            # Try direct download first
            try:
                download_file(NUSCENES_MINI_URL, tgz_path, "Downloading nuScenes mini")
            except Exception as e:
                print(f"\nDirect download failed: {e}")
                print("\nPlease download manually from:")
                print("  https://www.nuscenes.org/nuscenes#download")
                print(f"\nSave as: {tgz_path}")
                return

        # Extract
        extract_tgz(tgz_path, nuscenes_dir)
    else:
        print("nuScenes data already exists, skipping download.")

    # Convert to project format
    convert_nuscenes_to_project(nuscenes_dir, output_dir, max_frames=50)

    print("\n" + "=" * 60)
    print("Done! You can now run the annotation studio:")
    print(f"  python main.py --project {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
