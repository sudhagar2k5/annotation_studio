"""YOLO inference module for auto-detection with tracking."""

from typing import List, Dict, Optional, Tuple
from pathlib import Path
import numpy as np


def compute_iou(box1: List[float], box2: List[float]) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0
    return inter_area / union_area


def box_center(box: List[float]) -> Tuple[float, float]:
    """Get center of box [x1, y1, x2, y2]."""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def center_distance(box1: List[float], box2: List[float]) -> float:
    """Compute center distance between two boxes."""
    c1 = box_center(box1)
    c2 = box_center(box2)
    return ((c1[0] - c2[0])**2 + (c1[1] - c2[1])**2) ** 0.5


def box_size(box: List[float]) -> float:
    """Get diagonal size of box."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    return (w**2 + h**2) ** 0.5


class SimpleTracker:
    """IoU and center-distance based tracker for consistent object IDs across frames."""

    def __init__(self, iou_threshold: float = 0.1, max_distance_ratio: float = 1.5, max_age: int = 10):
        self.iou_threshold = iou_threshold  # Lower threshold for IoU matching
        self.max_distance_ratio = max_distance_ratio  # Max center distance as ratio of box size
        self.max_age = max_age  # frames to keep lost tracks
        self.tracks: Dict[str, Dict] = {}  # track_id -> {bbox, class, age, camera}
        self.next_id = 1

    def update(self, detections: List[Dict], camera_id: int = 0) -> List[Dict]:
        """Update tracks with new detections and assign track IDs.

        Args:
            detections: List of {class, bbox, conf}
            camera_id: Camera identifier

        Returns:
            Updated detections with track_id assigned
        """
        if not detections:
            # Age all tracks for this camera
            self._age_tracks(camera_id)
            return []

        # Get active tracks for this camera
        active_tracks = {
            tid: t for tid, t in self.tracks.items()
            if t.get('camera') == camera_id and t.get('age', 0) < self.max_age
        }

        det_boxes = [d['bbox'] for d in detections]
        det_classes = [d['class'] for d in detections]

        matched_dets = set()
        matched_tracks = set()
        assignments = {}  # det_idx -> track_id

        # Greedy matching: first by IoU, then by center distance
        for det_idx, det_box in enumerate(det_boxes):
            best_score = 0
            best_track = None

            for track_id, track in active_tracks.items():
                if track_id in matched_tracks:
                    continue
                # Only match same class
                if track.get('class') != det_classes[det_idx]:
                    continue

                track_box = track['bbox']

                # Compute IoU score
                iou = compute_iou(det_box, track_box)

                # Compute center distance score (normalized by box size)
                dist = center_distance(det_box, track_box)
                avg_size = (box_size(det_box) + box_size(track_box)) / 2
                dist_ratio = dist / max(avg_size, 1)

                # Combined score: IoU or distance-based
                if iou >= self.iou_threshold:
                    score = iou + 1.0  # IoU match gets bonus
                elif dist_ratio < self.max_distance_ratio:
                    score = 1.0 - (dist_ratio / self.max_distance_ratio)  # Distance-based score
                else:
                    score = 0

                if score > best_score:
                    best_score = score
                    best_track = track_id

            if best_track is not None and best_score > 0:
                assignments[det_idx] = best_track
                matched_dets.add(det_idx)
                matched_tracks.add(best_track)

        # Update matched tracks and assign new tracks
        result = []
        for det_idx, det in enumerate(detections):
            if det_idx in assignments:
                # Matched - use existing track ID
                track_id = assignments[det_idx]
                self.tracks[track_id] = {
                    'bbox': det['bbox'],
                    'class': det['class'],
                    'age': 0,
                    'camera': camera_id
                }
            else:
                # New detection - create new track
                track_id = str(self.next_id)
                self.next_id += 1
                self.tracks[track_id] = {
                    'bbox': det['bbox'],
                    'class': det['class'],
                    'age': 0,
                    'camera': camera_id
                }

            result.append({
                **det,
                'track_id': track_id
            })

        # Age unmatched tracks
        for track_id in active_tracks:
            if track_id not in matched_tracks:
                self.tracks[track_id]['age'] = self.tracks[track_id].get('age', 0) + 1

        return result

    def _age_tracks(self, camera_id: int):
        """Age tracks for a camera with no detections."""
        for track_id, track in self.tracks.items():
            if track.get('camera') == camera_id:
                track['age'] = track.get('age', 0) + 1

    def reset(self):
        """Reset all tracks."""
        self.tracks.clear()
        self.next_id = 1


# Global tracker instance
_tracker: Optional[SimpleTracker] = None


def get_tracker() -> SimpleTracker:
    """Get global tracker instance."""
    global _tracker
    if _tracker is None:
        _tracker = SimpleTracker()
    return _tracker


# COCO class mapping to our annotation classes
COCO_TO_OUR_CLASS = {
    0: "pedestrian",   # person -> pedestrian
    1: "bicycle",      # bicycle -> bicycle
    2: "car",          # car -> car
    16: "dog",         # dog -> dog
}

# Our class names for custom-trained model
CUSTOM_CLASS_NAMES = ["pedestrian", "cyclist", "bicycle", "dog", "cart", "stroller", "bollard"]


class YOLODetector:
    """YOLO-based object detector for annotation assistance."""

    def __init__(self, model_path: str = None):
        self.model = None
        self.model_path = model_path
        self._loaded = False
        self._use_pretrained = False

    def load_model(self, model_path: str = None) -> bool:
        """Load YOLO model."""
        if model_path:
            self.model_path = model_path

        try:
            from ultralytics import YOLO

            print("Loading pretrained YOLOv8m model (COCO)...")
            self.model = YOLO("yolov8m.pt")
            self._loaded = True
            self._use_pretrained = True
            print("Loaded pretrained YOLOv8m - detects: person, bicycle, car, dog")
            return True

        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.model is not None

    def detect(self, image_path: str, conf_threshold: float = 0.25) -> List[Dict]:
        """Run detection on an image."""
        if not self.is_loaded:
            if not self.load_model():
                return []

        try:
            results = self.model(image_path, conf=conf_threshold, verbose=False)
            detections = []

            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue

                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].cpu().numpy()

                    if self._use_pretrained:
                        if cls_id in COCO_TO_OUR_CLASS:
                            class_name = COCO_TO_OUR_CLASS[cls_id]
                            detections.append({
                                "class": class_name,
                                "bbox": xyxy.tolist(),
                                "conf": conf
                            })
                    else:
                        if cls_id < len(CUSTOM_CLASS_NAMES):
                            detections.append({
                                "class": CUSTOM_CLASS_NAMES[cls_id],
                                "bbox": xyxy.tolist(),
                                "conf": conf
                            })

            return detections

        except Exception as e:
            print(f"Detection error: {e}")
            return []

    def detect_all_cameras(self, camera_paths: Dict[int, str], conf_threshold: float = 0.25) -> Dict[int, List[Dict]]:
        """Run detection on all camera images."""
        results = {}
        for cam_id, path in camera_paths.items():
            if path and Path(path).exists():
                results[cam_id] = self.detect(path, conf_threshold)
            else:
                results[cam_id] = []
        return results


# Global detector instance
_detector: Optional[YOLODetector] = None


def get_detector() -> YOLODetector:
    """Get global detector instance."""
    global _detector
    if _detector is None:
        _detector = YOLODetector()
    return _detector
