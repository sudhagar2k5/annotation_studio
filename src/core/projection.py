"""3D to 2D projection utilities."""

import numpy as np
from typing import Optional, Tuple, Dict, List
from .calibration import CameraCalibration, Calibration
from .annotation import Box3D, Box2D, ObjectAnnotation


def project_point_to_camera(point_3d: np.ndarray,
                            camera: CameraCalibration) -> Tuple[Optional[np.ndarray], bool]:
    """Project a single 3D point to camera image coordinates.

    Args:
        point_3d: [x, y, z] point in LiDAR frame
        camera: Camera calibration

    Returns:
        point_2d: [x, y] in image coordinates or None if behind camera
        is_valid: True if point is in front of camera
    """
    # Transform to camera frame
    point_cam = camera.extrinsic.transform_points(point_3d.reshape(1, 3))[0]

    # Check if behind camera
    if point_cam[2] <= 0:
        return None, False

    # Project to image
    K = camera.intrinsic.matrix
    x = K[0, 0] * point_cam[0] / point_cam[2] + K[0, 2]
    y = K[1, 1] * point_cam[1] / point_cam[2] + K[1, 2]

    return np.array([x, y]), True


def project_box_3d_to_camera(box_3d: Box3D,
                             camera: CameraCalibration) -> Tuple[Optional[np.ndarray], bool]:
    """Project a 3D bounding box to a 2D bounding box in camera image.

    Args:
        box_3d: 3D bounding box
        camera: Camera calibration

    Returns:
        bbox_2d: [x_min, y_min, x_max, y_max] or None if not visible
        is_truncated: True if box is truncated at image boundary
    """
    # Get 3D corners
    corners_3d = box_3d.get_corners()

    # Project to 2D
    corners_2d, valid_mask = camera.project_points(corners_3d)

    # Check visibility
    if not np.any(valid_mask):
        return None, False

    # Use only valid corners
    valid_corners = corners_2d[valid_mask]

    # Compute bounding box
    x_min = np.min(valid_corners[:, 0])
    y_min = np.min(valid_corners[:, 1])
    x_max = np.max(valid_corners[:, 0])
    y_max = np.max(valid_corners[:, 1])

    # Clip to image bounds
    w, h = camera.image_size
    x_min_clipped = max(0, x_min)
    y_min_clipped = max(0, y_min)
    x_max_clipped = min(w, x_max)
    y_max_clipped = min(h, y_max)

    # Check if box has valid area after clipping
    if x_max_clipped <= x_min_clipped or y_max_clipped <= y_min_clipped:
        return None, False

    bbox_2d = np.array([x_min_clipped, y_min_clipped, x_max_clipped, y_max_clipped])

    # Check truncation
    is_truncated = (x_min < 0 or y_min < 0 or x_max > w or y_max > h)

    return bbox_2d, is_truncated


def project_box_3d_to_all_cameras(box_3d: Box3D,
                                  calibration: Calibration) -> Dict[str, Box2D]:
    """Project a 3D box to all cameras.

    Args:
        box_3d: 3D bounding box
        calibration: Calibration with all cameras

    Returns:
        Dict mapping camera_id (as string) to Box2D
    """
    result = {}

    for cam_id, camera in calibration.cameras.items():
        bbox_2d, is_truncated = project_box_3d_to_camera(box_3d, camera)

        if bbox_2d is not None:
            result[str(cam_id)] = Box2D(
                bbox=bbox_2d,
                visible=True,
                truncated=is_truncated,
                projected_from_3d=True
            )
        else:
            result[str(cam_id)] = Box2D(
                bbox=None,
                visible=False,
                truncated=False,
                projected_from_3d=True
            )

    return result


def update_annotation_2d_boxes(annotation: ObjectAnnotation,
                               calibration: Calibration) -> None:
    """Update 2D boxes for an annotation based on its 3D box.

    Args:
        annotation: Object annotation to update
        calibration: Camera calibration
    """
    new_boxes = project_box_3d_to_all_cameras(annotation.box_3d, calibration)
    annotation.box_2d = new_boxes


def get_box_3d_corners_2d(box_3d: Box3D,
                          camera: CameraCalibration) -> Tuple[np.ndarray, np.ndarray]:
    """Get projected 2D coordinates of all 3D box corners.

    Useful for drawing the 3D box outline on camera image.

    Args:
        box_3d: 3D bounding box
        camera: Camera calibration

    Returns:
        corners_2d: (8, 2) array of 2D corner coordinates
        valid_mask: (8,) boolean array, True if corner is in front of camera
    """
    corners_3d = box_3d.get_corners()
    return camera.project_points(corners_3d)


def draw_box_3d_on_image(box_3d: Box3D,
                         camera: CameraCalibration,
                         image: np.ndarray,
                         color: Tuple[int, int, int] = (0, 255, 0),
                         thickness: int = 2) -> np.ndarray:
    """Draw 3D bounding box projection on camera image.

    Args:
        box_3d: 3D bounding box
        camera: Camera calibration
        image: Image to draw on (modified in place)
        color: RGB color
        thickness: Line thickness

    Returns:
        Image with 3D box drawn
    """
    import cv2

    corners_2d, valid_mask = get_box_3d_corners_2d(box_3d, camera)

    # Define edges of the 3D box
    # Bottom face: 0-1-2-3, Top face: 4-5-6-7
    # Vertical edges: 0-4, 1-5, 2-6, 3-7
    edges = [
        # Bottom face
        (0, 1), (1, 2), (2, 3), (3, 0),
        # Top face
        (4, 5), (5, 6), (6, 7), (7, 4),
        # Vertical edges
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    for i, j in edges:
        # Only draw edge if both corners are valid
        if valid_mask[i] and valid_mask[j]:
            pt1 = tuple(corners_2d[i].astype(int))
            pt2 = tuple(corners_2d[j].astype(int))

            # Check if points are within reasonable bounds
            w, h = camera.image_size
            if (-1000 < pt1[0] < w + 1000 and -1000 < pt1[1] < h + 1000 and
                -1000 < pt2[0] < w + 1000 and -1000 < pt2[1] < h + 1000):
                cv2.line(image, pt1, pt2, color, thickness)

    return image


def project_lidar_to_camera(points: np.ndarray,
                            camera: CameraCalibration,
                            return_depths: bool = False) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Project LiDAR points to camera image coordinates.

    Args:
        points: (N, 3) array of 3D points in LiDAR frame
        camera: Camera calibration
        return_depths: If True, also return depth values

    Returns:
        points_2d: (M, 2) array of valid 2D points
        valid_indices: (M,) array of indices into original points array
        depths: (M,) array of depth values (if return_depths=True)
    """
    # Project points
    points_2d, valid_mask = camera.project_points(points)

    # Filter to points within image bounds
    w, h = camera.image_size
    in_image = (
        (points_2d[:, 0] >= 0) & (points_2d[:, 0] < w) &
        (points_2d[:, 1] >= 0) & (points_2d[:, 1] < h)
    )
    valid_mask = valid_mask & in_image

    # Get valid points
    valid_indices = np.where(valid_mask)[0]
    valid_points_2d = points_2d[valid_mask]

    if return_depths:
        # Calculate depths
        points_cam = camera.extrinsic.transform_points(points)
        depths = points_cam[valid_mask, 2]
        return valid_points_2d, valid_indices, depths

    return valid_points_2d, valid_indices, None


def colorize_points_by_depth(depths: np.ndarray,
                             min_depth: float = 0.5,
                             max_depth: float = 50.0) -> np.ndarray:
    """Generate colors for points based on depth.

    Args:
        depths: (N,) array of depth values
        min_depth: Minimum depth for color mapping
        max_depth: Maximum depth for color mapping

    Returns:
        colors: (N, 3) array of RGB colors (0-255)
    """
    import cv2

    # Normalize depths
    depths_norm = (depths - min_depth) / (max_depth - min_depth)
    depths_norm = np.clip(depths_norm, 0, 1)

    # Convert to uint8 for colormap
    depths_uint8 = (depths_norm * 255).astype(np.uint8)

    # Apply colormap (using JET or similar)
    # OpenCV colormap expects single channel
    colored = cv2.applyColorMap(depths_uint8.reshape(-1, 1), cv2.COLORMAP_JET)
    colors = colored.reshape(-1, 3)

    # Convert BGR to RGB
    colors = colors[:, ::-1]

    return colors
