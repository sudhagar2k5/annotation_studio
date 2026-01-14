"""Geometric utilities for annotation operations."""

import numpy as np
from typing import Tuple, Optional, List


def rotation_matrix_z(yaw: float) -> np.ndarray:
    """Create a rotation matrix for rotation around Z axis.

    Args:
        yaw: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cos_y, -sin_y, 0],
        [sin_y,  cos_y, 0],
        [0,      0,     1]
    ], dtype=np.float64)


def rotation_matrix_y(pitch: float) -> np.ndarray:
    """Create a rotation matrix for rotation around Y axis.

    Args:
        pitch: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    return np.array([
        [ cos_p, 0, sin_p],
        [ 0,     1, 0    ],
        [-sin_p, 0, cos_p]
    ], dtype=np.float64)


def rotation_matrix_x(roll: float) -> np.ndarray:
    """Create a rotation matrix for rotation around X axis.

    Args:
        roll: Rotation angle in radians

    Returns:
        3x3 rotation matrix
    """
    cos_r, sin_r = np.cos(roll), np.sin(roll)
    return np.array([
        [1, 0,      0     ],
        [0, cos_r, -sin_r],
        [0, sin_r,  cos_r]
    ], dtype=np.float64)


def euler_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert Euler angles to rotation matrix (ZYX convention).

    Args:
        roll: Rotation around X axis (radians)
        pitch: Rotation around Y axis (radians)
        yaw: Rotation around Z axis (radians)

    Returns:
        3x3 rotation matrix
    """
    Rz = rotation_matrix_z(yaw)
    Ry = rotation_matrix_y(pitch)
    Rx = rotation_matrix_x(roll)
    return Rz @ Ry @ Rx


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert rotation matrix to Euler angles (ZYX convention).

    Args:
        R: 3x3 rotation matrix

    Returns:
        (roll, pitch, yaw) in radians
    """
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)

    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0

    return roll, pitch, yaw


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi] range.

    Args:
        angle: Angle in radians

    Returns:
        Normalized angle in [-pi, pi]
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle < -np.pi:
        angle += 2 * np.pi
    return angle


def angle_difference(a1: float, a2: float) -> float:
    """Calculate the smallest difference between two angles.

    Args:
        a1: First angle in radians
        a2: Second angle in radians

    Returns:
        Signed difference in radians
    """
    diff = normalize_angle(a2 - a1)
    return diff


def interpolate_angle(a1: float, a2: float, t: float) -> float:
    """Interpolate between two angles using shortest path.

    Args:
        a1: Start angle in radians
        a2: End angle in radians
        t: Interpolation factor [0, 1]

    Returns:
        Interpolated angle
    """
    diff = angle_difference(a1, a2)
    return normalize_angle(a1 + diff * t)


def point_in_box_2d(point: np.ndarray, bbox: np.ndarray) -> bool:
    """Check if a 2D point is inside a bounding box.

    Args:
        point: [x, y] point
        bbox: [x_min, y_min, x_max, y_max] bounding box

    Returns:
        True if point is inside box
    """
    x, y = point
    x_min, y_min, x_max, y_max = bbox
    return x_min <= x <= x_max and y_min <= y <= y_max


def box_2d_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Calculate IoU between two 2D bounding boxes.

    Args:
        box1: [x_min, y_min, x_max, y_max]
        box2: [x_min, y_min, x_max, y_max]

    Returns:
        IoU value [0, 1]
    """
    # Intersection
    x_min = max(box1[0], box2[0])
    y_min = max(box1[1], box2[1])
    x_max = min(box1[2], box2[2])
    y_max = min(box1[3], box2[3])

    if x_max <= x_min or y_max <= y_min:
        return 0.0

    intersection = (x_max - x_min) * (y_max - y_min)

    # Union
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def box_3d_volume(dimensions: np.ndarray) -> float:
    """Calculate volume of a 3D box.

    Args:
        dimensions: [length, width, height]

    Returns:
        Volume
    """
    return dimensions[0] * dimensions[1] * dimensions[2]


def box_3d_iou(box1_center: np.ndarray, box1_dims: np.ndarray, box1_yaw: float,
               box2_center: np.ndarray, box2_dims: np.ndarray, box2_yaw: float) -> float:
    """Calculate approximate 3D IoU between two axis-aligned boxes.

    Note: This is an approximation that assumes boxes are roughly aligned.
    For accurate IoU with rotated boxes, use a more sophisticated algorithm.

    Args:
        box1_center, box1_dims, box1_yaw: First box parameters
        box2_center, box2_dims, box2_yaw: Second box parameters

    Returns:
        Approximate IoU value [0, 1]
    """
    # Simple axis-aligned approximation
    l1, w1, h1 = box1_dims
    l2, w2, h2 = box2_dims

    # Half dimensions
    hl1, hw1, hh1 = l1/2, w1/2, h1/2
    hl2, hw2, hh2 = l2/2, w2/2, h2/2

    # Box 1 bounds
    x1_min, x1_max = box1_center[0] - hl1, box1_center[0] + hl1
    y1_min, y1_max = box1_center[1] - hw1, box1_center[1] + hw1
    z1_min, z1_max = box1_center[2] - hh1, box1_center[2] + hh1

    # Box 2 bounds
    x2_min, x2_max = box2_center[0] - hl2, box2_center[0] + hl2
    y2_min, y2_max = box2_center[1] - hw2, box2_center[1] + hw2
    z2_min, z2_max = box2_center[2] - hh2, box2_center[2] + hh2

    # Intersection
    x_overlap = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
    y_overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
    z_overlap = max(0, min(z1_max, z2_max) - max(z1_min, z2_min))

    intersection = x_overlap * y_overlap * z_overlap

    # Union
    vol1 = l1 * w1 * h1
    vol2 = l2 * w2 * h2
    union = vol1 + vol2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def points_in_box_3d(points: np.ndarray, center: np.ndarray,
                     dimensions: np.ndarray, yaw: float) -> np.ndarray:
    """Find points inside a 3D bounding box.

    Args:
        points: (N, 3) array of 3D points
        center: [x, y, z] box center
        dimensions: [length, width, height]
        yaw: Rotation around Z axis

    Returns:
        Boolean mask of shape (N,), True for points inside the box
    """
    # Translate points to box center
    points_centered = points - center

    # Rotate points to box frame (inverse rotation)
    R = rotation_matrix_z(-yaw)
    points_rotated = (R @ points_centered.T).T

    # Check bounds
    l, w, h = dimensions
    hl, hw, hh = l/2, w/2, h/2

    mask = (
        (points_rotated[:, 0] >= -hl) & (points_rotated[:, 0] <= hl) &
        (points_rotated[:, 1] >= -hw) & (points_rotated[:, 1] <= hw) &
        (points_rotated[:, 2] >= -hh) & (points_rotated[:, 2] <= hh)
    )

    return mask


def count_points_in_box(points: np.ndarray, center: np.ndarray,
                        dimensions: np.ndarray, yaw: float) -> int:
    """Count LiDAR points inside a 3D bounding box.

    Args:
        points: (N, 3) array of 3D points
        center: [x, y, z] box center
        dimensions: [length, width, height]
        yaw: Rotation around Z axis

    Returns:
        Number of points inside the box
    """
    mask = points_in_box_3d(points, center, dimensions, yaw)
    return int(np.sum(mask))


def fit_box_to_points(points: np.ndarray,
                      initial_yaw: float = 0.0) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit a minimal 3D bounding box to a set of points.

    Args:
        points: (N, 3) array of 3D points
        initial_yaw: Initial yaw angle estimate

    Returns:
        center: [x, y, z] box center
        dimensions: [length, width, height]
        yaw: Optimal yaw angle
    """
    if len(points) == 0:
        return np.zeros(3), np.ones(3), 0.0

    # Simple approach: use axis-aligned bounding box
    min_coords = np.min(points, axis=0)
    max_coords = np.max(points, axis=0)

    center = (min_coords + max_coords) / 2
    dimensions = max_coords - min_coords

    # Ensure minimum dimensions
    dimensions = np.maximum(dimensions, 0.1)

    return center, dimensions, initial_yaw


def distance_point_to_line_2d(point: np.ndarray,
                               line_start: np.ndarray,
                               line_end: np.ndarray) -> float:
    """Calculate perpendicular distance from point to line segment in 2D.

    Args:
        point: [x, y] point
        line_start: [x, y] line start
        line_end: [x, y] line end

    Returns:
        Distance to line
    """
    line_vec = line_end - line_start
    point_vec = point - line_start

    line_len = np.linalg.norm(line_vec)
    if line_len < 1e-6:
        return np.linalg.norm(point_vec)

    line_unit = line_vec / line_len

    # Project point onto line
    proj_length = np.dot(point_vec, line_unit)
    proj_length = np.clip(proj_length, 0, line_len)

    # Closest point on line
    closest = line_start + proj_length * line_unit

    return np.linalg.norm(point - closest)
