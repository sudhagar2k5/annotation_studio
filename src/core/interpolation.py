"""Track interpolation between keyframes."""

import numpy as np
from typing import Dict, List, Tuple, Optional
from .annotation import ObjectAnnotation, Box3D, FrameAnnotation
from ..utils.geometry import interpolate_angle


def interpolate_box_3d(box1: Box3D, box2: Box3D, t: float) -> Box3D:
    """Interpolate between two 3D boxes.

    Args:
        box1: Start box
        box2: End box
        t: Interpolation factor [0, 1]

    Returns:
        Interpolated Box3D
    """
    # Linear interpolation for center
    center = box1.center * (1 - t) + box2.center * t

    # Linear interpolation for dimensions
    dimensions = box1.dimensions * (1 - t) + box2.dimensions * t

    # Angle interpolation for rotation (using shortest path)
    rotation = np.zeros(3)
    for i in range(3):
        rotation[i] = interpolate_angle(box1.rotation[i], box2.rotation[i], t)

    return Box3D(center=center, dimensions=dimensions, rotation=rotation)


def interpolate_annotation(ann1: ObjectAnnotation,
                          ann2: ObjectAnnotation,
                          t: float) -> ObjectAnnotation:
    """Interpolate between two annotations.

    Args:
        ann1: Start annotation
        ann2: End annotation
        t: Interpolation factor [0, 1]

    Returns:
        Interpolated ObjectAnnotation
    """
    # Interpolate 3D box
    box_3d = interpolate_box_3d(ann1.box_3d, ann2.box_3d, t)

    # Create new annotation
    interpolated = ObjectAnnotation(
        object_id="",  # Will be assigned a new UUID
        class_name=ann1.class_name,  # Use start class
        box_3d=box_3d,
        track_id=ann1.track_id,
        occlusion=ann1.occlusion if t < 0.5 else ann2.occlusion,
        attributes=ann1.attributes.copy(),
        annotator=ann1.annotator,
        notes=f"Interpolated (t={t:.2f})"
    )

    return interpolated


def interpolate_track(annotations: Dict[str, FrameAnnotation],
                      track_id: str,
                      frame_ids: List[str]) -> Dict[str, ObjectAnnotation]:
    """Interpolate a track between keyframes.

    Args:
        annotations: All frame annotations
        track_id: Track ID to interpolate
        frame_ids: Ordered list of all frame IDs

    Returns:
        Dict mapping frame_id to interpolated ObjectAnnotation
    """
    result = {}

    # Find keyframes (frames where this track has annotations)
    keyframes = []
    keyframe_annotations = {}

    for frame_id in frame_ids:
        if frame_id in annotations:
            for obj in annotations[frame_id].objects:
                if obj.track_id == track_id:
                    keyframes.append(frame_id)
                    keyframe_annotations[frame_id] = obj
                    break

    if len(keyframes) < 2:
        return result  # Need at least 2 keyframes to interpolate

    # Convert frame_ids to indices for interpolation
    frame_idx_map = {fid: i for i, fid in enumerate(frame_ids)}

    # Interpolate between consecutive keyframes
    for i in range(len(keyframes) - 1):
        start_frame = keyframes[i]
        end_frame = keyframes[i + 1]

        start_idx = frame_idx_map[start_frame]
        end_idx = frame_idx_map[end_frame]

        start_ann = keyframe_annotations[start_frame]
        end_ann = keyframe_annotations[end_frame]

        # Interpolate intermediate frames
        for idx in range(start_idx + 1, end_idx):
            frame_id = frame_ids[idx]
            t = (idx - start_idx) / (end_idx - start_idx)

            interpolated = interpolate_annotation(start_ann, end_ann, t)
            result[frame_id] = interpolated

    return result


def apply_interpolation(annotations: Dict[str, FrameAnnotation],
                        track_id: str,
                        frame_ids: List[str],
                        calibration=None) -> int:
    """Apply interpolation results to annotations.

    Args:
        annotations: All frame annotations (modified in place)
        track_id: Track ID to interpolate
        frame_ids: Ordered list of all frame IDs
        calibration: Optional calibration for 2D box projection

    Returns:
        Number of frames interpolated
    """
    from .projection import update_annotation_2d_boxes

    interpolated = interpolate_track(annotations, track_id, frame_ids)

    for frame_id, obj in interpolated.items():
        # Get or create frame annotation
        if frame_id not in annotations:
            annotations[frame_id] = FrameAnnotation(frame_id=frame_id)

        # Remove any existing annotation for this track
        frame_ann = annotations[frame_id]
        existing = None
        for existing_obj in frame_ann.objects:
            if existing_obj.track_id == track_id:
                existing = existing_obj
                break

        if existing:
            frame_ann.remove_object(existing.object_id)

        # Update 2D boxes if calibration available
        if calibration:
            update_annotation_2d_boxes(obj, calibration)

        # Add interpolated annotation
        frame_ann.add_object(obj)

    return len(interpolated)


def copy_annotation_to_frame(source_ann: ObjectAnnotation,
                             target_frame_id: str,
                             annotations: Dict[str, FrameAnnotation],
                             calibration=None) -> ObjectAnnotation:
    """Copy an annotation to another frame.

    Args:
        source_ann: Annotation to copy
        target_frame_id: Target frame ID
        annotations: All frame annotations (modified in place)
        calibration: Optional calibration for 2D box projection

    Returns:
        The copied annotation
    """
    from .projection import update_annotation_2d_boxes

    # Create copy with new ID
    copied = ObjectAnnotation(
        object_id="",  # Will get new UUID
        class_name=source_ann.class_name,
        box_3d=Box3D(
            center=source_ann.box_3d.center.copy(),
            dimensions=source_ann.box_3d.dimensions.copy(),
            rotation=source_ann.box_3d.rotation.copy()
        ),
        track_id=source_ann.track_id,
        occlusion=source_ann.occlusion,
        attributes=source_ann.attributes.copy(),
        annotator=source_ann.annotator,
        notes=f"Copied from previous frame"
    )

    # Update 2D boxes
    if calibration:
        update_annotation_2d_boxes(copied, calibration)

    # Get or create target frame
    if target_frame_id not in annotations:
        annotations[target_frame_id] = FrameAnnotation(frame_id=target_frame_id)

    annotations[target_frame_id].add_object(copied)

    return copied


def get_track_keyframes(annotations: Dict[str, FrameAnnotation],
                        track_id: str,
                        frame_ids: List[str]) -> List[Tuple[str, ObjectAnnotation]]:
    """Get all keyframes for a track.

    Args:
        annotations: All frame annotations
        track_id: Track ID
        frame_ids: Ordered list of all frame IDs

    Returns:
        List of (frame_id, ObjectAnnotation) tuples for keyframes
    """
    keyframes = []

    for frame_id in frame_ids:
        if frame_id in annotations:
            for obj in annotations[frame_id].objects:
                if obj.track_id == track_id:
                    keyframes.append((frame_id, obj))
                    break

    return keyframes


def estimate_velocity(annotations: Dict[str, FrameAnnotation],
                      track_id: str,
                      frame_ids: List[str],
                      fps: float = 10.0) -> Optional[np.ndarray]:
    """Estimate velocity of a tracked object.

    Args:
        annotations: All frame annotations
        track_id: Track ID
        frame_ids: Ordered list of all frame IDs
        fps: Frames per second

    Returns:
        Velocity vector [vx, vy, vz] in m/s or None if can't estimate
    """
    keyframes = get_track_keyframes(annotations, track_id, frame_ids)

    if len(keyframes) < 2:
        return None

    # Get first and last positions
    first_frame, first_ann = keyframes[0]
    last_frame, last_ann = keyframes[-1]

    # Calculate frame difference
    frame_idx_map = {fid: i for i, fid in enumerate(frame_ids)}
    frame_diff = frame_idx_map[last_frame] - frame_idx_map[first_frame]

    if frame_diff == 0:
        return None

    # Calculate velocity
    time_diff = frame_diff / fps  # seconds
    position_diff = last_ann.box_3d.center - first_ann.box_3d.center
    velocity = position_diff / time_diff

    return velocity


def predict_next_position(annotation: ObjectAnnotation,
                          velocity: Optional[np.ndarray],
                          frames_ahead: int = 1,
                          fps: float = 10.0) -> Box3D:
    """Predict position of an object in future frames.

    Args:
        annotation: Current annotation
        velocity: Estimated velocity (or None for stationary)
        frames_ahead: Number of frames to predict ahead
        fps: Frames per second

    Returns:
        Predicted Box3D
    """
    box = annotation.box_3d
    predicted_center = box.center.copy()

    if velocity is not None:
        time_ahead = frames_ahead / fps
        predicted_center = box.center + velocity * time_ahead

    return Box3D(
        center=predicted_center,
        dimensions=box.dimensions.copy(),
        rotation=box.rotation.copy()
    )
