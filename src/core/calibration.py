# -*- coding: utf-8 -*-
"""Camera calibration module for 2D-3D projection."""

import json
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class CameraIntrinsic:
    """Camera intrinsic parameters."""
    def __init__(self, fx=800, fy=800, cx=800, cy=450):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.matrix = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float64)


class CameraExtrinsic:
    """Camera extrinsic parameters (transform from LiDAR to camera)."""
    def __init__(self, rotation=None, translation=None):
        self.rotation = rotation if rotation is not None else np.eye(3)
        self.translation = translation if translation is not None else np.zeros(3)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Transform points from LiDAR to camera frame."""
        return (self.rotation @ points.T).T + self.translation


class CameraCalibration:
    """Camera calibration with intrinsic and extrinsic parameters."""
    def __init__(self, camera_id: int = 0, image_size=(1600, 900)):
        self.camera_id = camera_id
        self.image_size = image_size
        self.intrinsic = CameraIntrinsic()
        self.extrinsic = CameraExtrinsic()

    def project_points(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project 3D points to 2D image coordinates.

        Returns:
            points_2d: (N, 2) array
            valid_mask: (N,) boolean array
        """
        points_cam = self.extrinsic.transform_points(points)
        valid_mask = points_cam[:, 2] > 0

        points_2d = np.zeros((len(points), 2))
        if np.any(valid_mask):
            K = self.intrinsic.matrix
            z = points_cam[valid_mask, 2]
            points_2d[valid_mask, 0] = K[0, 0] * points_cam[valid_mask, 0] / z + K[0, 2]
            points_2d[valid_mask, 1] = K[1, 1] * points_cam[valid_mask, 1] / z + K[1, 2]

        return points_2d, valid_mask


class Calibration:
    """Project calibration data (placeholder for compatibility)."""

    def __init__(self):
        self.cameras = {}
        self.lidar = {}

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        calib = cls()
        calib.cameras = data.get("cameras", {})
        calib.lidar = data.get("lidar", {})
        return calib

    def to_dict(self) -> dict:
        return {"cameras": self.cameras, "lidar": self.lidar}


class CalibrationManager:
    """Manages camera calibrations with support for actual calibration files."""

    # Fallback camera viewing direction angles (degrees from forward)
    # Used when no calibration file is available
    CAMERA_ANGLES = {
        0: 55,    # CAM_FRONT_LEFT - looks forward-left
        1: -55,   # CAM_FRONT_RIGHT - looks forward-right
        2: 110,   # CAM_BACK_LEFT - looks backward-left
        3: -110,  # CAM_BACK_RIGHT - looks backward-right
    }

    DEPTH_SCALES = {
        0: 1.0,
        1: 1.0,
        2: 1.0,
        3: 1.0,
    }

    CAMERA_FOV = 65

    CLASS_DIMS = {
        "pedestrian": (0.6, 0.6, 1.7),
        "cyclist": (1.8, 0.6, 1.7),
        "car": (4.5, 1.8, 1.5),
        "truck": (6.0, 2.5, 2.5),
        "bus": (10.0, 2.5, 3.0),
        "bicycle": (1.8, 0.5, 1.0),
        "dog": (0.8, 0.4, 0.6),
        "motorcycle": (2.0, 0.8, 1.5),
        "person": (0.6, 0.6, 1.7),
    }

    CLASS_HEIGHTS = {
        "pedestrian": 1.7,
        "cyclist": 1.7,
        "car": 1.5,
        "truck": 2.5,
        "bus": 3.0,
        "bicycle": 1.0,
        "dog": 0.6,
        "motorcycle": 1.5,
        "person": 1.7,
    }

    def __init__(self, calibration_path: Optional[str] = None):
        self.calibrations = {}  # camera_id -> calibration data
        self.has_calibration = False
        self.focal_length = 600  # Fallback focal length

        if calibration_path:
            self.load_calibration(calibration_path)

    # Mapping from UI camera folder index to nuScenes channel name
    # download_nuscenes.py uses: camera_0=FRONT_LEFT, camera_1=FRONT_RIGHT, etc.
    UI_TO_CHANNEL = {
        0: 'CAM_FRONT_LEFT',
        1: 'CAM_FRONT_RIGHT',
        2: 'CAM_BACK_LEFT',
        3: 'CAM_BACK_RIGHT',
    }

    def load_calibration(self, calib_path: str) -> bool:
        """Load calibration from JSON file."""
        path = Path(calib_path)
        if not path.exists():
            print(f"Calibration file not found: {calib_path}")
            return False

        try:
            with open(path, 'r') as f:
                data = json.load(f)

            # Build channel to calibration ID mapping
            channel_to_id = {}
            for cam_id_str, cam_data in data.items():
                channel = cam_data.get('channel', '')
                if channel:
                    channel_to_id[channel] = int(cam_id_str)

            # First pass: map UI camera indices to correct calibration by channel name
            channel_to_data = {}
            for cam_id_str, cam_data in data.items():
                channel = cam_data.get('channel', '')

                calib_data = {
                    'intrinsic': np.array(cam_data.get('intrinsic', np.eye(3).tolist())),
                    'extrinsic': np.array(cam_data.get('extrinsic', np.eye(4).tolist())),
                    'rotation': np.array(cam_data.get('rotation', np.eye(3).tolist())),
                    'translation': np.array(cam_data.get('translation', [0, 0, 0])),
                    'width': cam_data.get('width', 1920),
                    'height': cam_data.get('height', 1280),
                    'fx': cam_data.get('fx', 1000),
                    'fy': cam_data.get('fy', 1000),
                    'cx': cam_data.get('cx', 960),
                    'cy': cam_data.get('cy', 640),
                    'channel': channel,
                }

                if channel:
                    channel_to_data[channel] = calib_data

            # Map UI camera indices to calibration based on channel names
            for ui_idx, ui_channel in self.UI_TO_CHANNEL.items():
                if ui_channel in channel_to_data:
                    self.calibrations[ui_idx] = channel_to_data[ui_channel]
                    print(f"  Mapped camera_{ui_idx} -> {ui_channel}")

            self.has_calibration = len(self.calibrations) > 0
            print(f"Loaded calibration for {len(data)} cameras")
            return True

        except Exception as e:
            print(f"Error loading calibration: {e}")
            return False

    def get_calibration(self, camera_id: int) -> Optional[dict]:
        """Get calibration data for a camera."""
        return self.calibrations.get(camera_id)

    def estimate_3d_from_2d_bbox_with_calib(self, bbox, camera_id, class_name, image_size=None):
        """Estimate 3D position using actual calibration matrices.

        This uses proper camera projection math when calibration is available.
        """
        calib = self.calibrations.get(camera_id)
        if calib is None:
            return self.estimate_3d_from_2d_bbox(bbox, camera_id, class_name, image_size=image_size)

        # Get 2D bbox center
        cx_2d = (bbox[0] + bbox[2]) / 2
        cy_2d = (bbox[1] + bbox[3]) / 2
        box_height = bbox[3] - bbox[1]

        # Get camera parameters
        K = calib['intrinsic']
        extrinsic = calib['extrinsic']  # 4x4 vehicle-to-camera transform
        fx, fy = calib['fx'], calib['fy']
        cx, cy = calib['cx'], calib['cy']
        img_w, img_h = calib['width'], calib['height']

        if image_size is None:
            image_size = (img_w, img_h)

        # Object dimensions
        dims = np.array(self.CLASS_DIMS.get(class_name, (1.0, 1.0, 1.7)))
        real_height = self.CLASS_HEIGHTS.get(class_name, 1.7)

        # Estimate depth from bbox height using actual focal length
        if box_height > 20:
            depth = (real_height * fy) / box_height
            depth = np.clip(depth, 2, 80)
        else:
            depth = 15

        # Convert 2D pixel to normalized camera coordinates
        x_cam_norm = (cx_2d - cx) / fx
        y_cam_norm = (cy_2d - cy) / fy

        # Point in camera frame at estimated depth
        # Camera frame: Z forward, X right, Y down (OpenCV convention)
        point_cam = np.array([
            x_cam_norm * depth,  # X (right)
            y_cam_norm * depth,  # Y (down)
            depth,               # Z (forward/depth)
            1.0
        ])

        # Transform from camera to vehicle/ego frame
        # nuScenes extrinsic is camera-to-ego transform (camera pose in ego frame)
        # So we use it directly: P_ego = extrinsic @ P_cam
        extrinsic = np.array(extrinsic)
        point_ego = extrinsic @ point_cam

        # nuScenes ego frame: X forward, Y left, Z up
        # The point is now in ego coordinates
        center = np.array([
            point_ego[0],
            point_ego[1],
            dims[2] / 2  # Place object on ground
        ])

        # Debug output to trace projection
        x_sign = 'FRONT' if center[0] > 0 else 'BACK'
        y_sign = 'LEFT' if center[1] > 0 else 'RIGHT'
        quadrant = f'{x_sign}-{y_sign}'
        print(f"  [Projection] Camera {camera_id} ({calib.get('channel', 'UNKNOWN')}) -> "
              f"3D: ({center[0]:.1f}, {center[1]:.1f}) -> BEV: {quadrant}", flush=True)

        return center, dims

    def estimate_3d_from_2d_bbox(self, bbox, camera_id, class_name, lidar_points=None, image_size=(1600, 900)):
        """Estimate 3D position from 2D detection (fallback without calibration)."""
        # If we have calibration, use it
        if self.has_calibration and camera_id in self.calibrations:
            return self.estimate_3d_from_2d_bbox_with_calib(bbox, camera_id, class_name, image_size)

        # Fallback angle-based estimation
        cx_2d = (bbox[0] + bbox[2]) / 2
        box_height = bbox[3] - bbox[1]

        dims = np.array(self.CLASS_DIMS.get(class_name, (1.0, 1.0, 1.7)))
        real_height = self.CLASS_HEIGHTS.get(class_name, 1.7)

        # Estimate depth from bbox height
        if box_height > 20:
            depth = (real_height * self.focal_length) / box_height
            depth = np.clip(depth, 3, 50)
        else:
            depth = 10

        # Camera angle
        angle_deg = self.CAMERA_ANGLES.get(camera_id, 0)
        angle_rad = np.radians(angle_deg)

        # Horizontal offset
        img_cx = image_size[0] / 2
        horizontal_offset = (cx_2d - img_cx) / image_size[0]
        lateral = horizontal_offset * depth * 0.8

        # Calculate raw position in camera direction
        x_raw = depth * np.cos(angle_rad) - lateral * np.sin(angle_rad)
        y_raw = depth * np.sin(angle_rad) + lateral * np.cos(angle_rad)

        # Apply 90 CCW rotation for correct BEV quadrant placement
        x_ego = -y_raw
        y_ego = x_raw

        z_ego = dims[2] / 2

        center = np.array([x_ego, y_ego, z_ego])
        return center, dims


_calib_manager = None

def get_calibration_manager(calibration_path: Optional[str] = None) -> CalibrationManager:
    """Get global calibration manager instance."""
    global _calib_manager
    if _calib_manager is None or calibration_path is not None:
        _calib_manager = CalibrationManager(calibration_path)
    return _calib_manager


def reset_calibration_manager():
    """Reset the global calibration manager."""
    global _calib_manager
    _calib_manager = None
