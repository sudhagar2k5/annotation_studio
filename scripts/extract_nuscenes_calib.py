#!/usr/bin/env python3
"""Extract calibration from nuScenes metadata and create calibration.json."""

import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation


def quaternion_to_rotation_matrix(q):
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix."""
    # nuScenes uses [w, x, y, z] format
    r = Rotation.from_quat([q[1], q[2], q[3], q[0]])  # scipy uses [x, y, z, w]
    return r.as_matrix()


def extract_nuscenes_calibration(nuscenes_path: str, output_path: str):
    """Extract calibration from nuScenes metadata."""
    nuscenes_path = Path(nuscenes_path)
    output_path = Path(output_path)

    # Load nuScenes metadata
    with open(nuscenes_path / "v1.0-mini" / "calibrated_sensor.json", 'r') as f:
        calibrated_sensors = json.load(f)

    with open(nuscenes_path / "v1.0-mini" / "sensor.json", 'r') as f:
        sensors = json.load(f)

    # Create sensor token to channel mapping
    sensor_map = {s['token']: s['channel'] for s in sensors}

    # nuScenes camera order: CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT, CAM_FRONT_LEFT
    # We'll use: 0=FRONT, 1=FRONT_LEFT, 2=FRONT_RIGHT, 3=BACK, etc.
    camera_order = {
        'CAM_FRONT': 0,
        'CAM_FRONT_LEFT': 1,
        'CAM_FRONT_RIGHT': 2,
        'CAM_BACK': 3,
        'CAM_BACK_LEFT': 4,
        'CAM_BACK_RIGHT': 5,
    }

    calibration = {}

    for calib in calibrated_sensors:
        sensor_token = calib['sensor_token']
        channel = sensor_map.get(sensor_token, '')

        if channel.startswith('CAM_'):
            cam_id = camera_order.get(channel, -1)
            if cam_id < 0:
                continue

            # Get intrinsic matrix
            camera_intrinsic = np.array(calib['camera_intrinsic'])
            fx = camera_intrinsic[0, 0]
            fy = camera_intrinsic[1, 1]
            cx = camera_intrinsic[0, 2]
            cy = camera_intrinsic[1, 2]

            # Get extrinsic (camera to ego)
            translation = np.array(calib['translation'])
            rotation_quat = calib['rotation']
            rotation_matrix = quaternion_to_rotation_matrix(rotation_quat)

            # Build 4x4 extrinsic matrix (camera to ego)
            extrinsic = np.eye(4)
            extrinsic[:3, :3] = rotation_matrix
            extrinsic[:3, 3] = translation

            calibration[cam_id] = {
                'channel': channel,
                'intrinsic': camera_intrinsic.tolist(),
                'extrinsic': extrinsic.tolist(),
                'rotation': rotation_matrix.tolist(),
                'translation': translation.tolist(),
                'fx': float(fx),
                'fy': float(fy),
                'cx': float(cx),
                'cy': float(cy),
                'width': 1600,  # nuScenes image width
                'height': 900,  # nuScenes image height
            }

            print(f"Camera {cam_id} ({channel}):")
            print(f"  fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")

    # Save calibration
    output_path.mkdir(parents=True, exist_ok=True)
    calib_file = output_path / "calibration.json"
    with open(calib_file, 'w') as f:
        json.dump(calibration, f, indent=2)

    print(f"\nSaved calibration to {calib_file}")
    print(f"Total cameras: {len(calibration)}")
    return calibration


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Extract nuScenes calibration")
    parser.add_argument("--nuscenes", type=str,
                       default="C:/Users/sudha/annotation/annotation_studio/nuscenes_data",
                       help="Path to nuScenes data")
    parser.add_argument("--output", type=str,
                       default="C:/Users/sudha/annotation/annotation_studio/nuscenes_project/calibration",
                       help="Output directory")

    args = parser.parse_args()
    extract_nuscenes_calibration(args.nuscenes, args.output)


if __name__ == "__main__":
    main()
