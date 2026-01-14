"""Image loading utilities."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import cv2


class ImageLoader:
    """Loader for camera images with caching support."""

    def __init__(self, cache_size: int = 20):
        """Initialize image loader.

        Args:
            cache_size: Maximum number of images to cache in memory
        """
        self._cache: dict = {}
        self._cache_order: list = []
        self._cache_size = cache_size

    def load(self, file_path: str, as_rgb: bool = True) -> Optional[np.ndarray]:
        """Load an image from file.

        Args:
            file_path: Path to the image file
            as_rgb: If True, convert BGR to RGB

        Returns:
            Image as numpy array (H, W, 3) or None if failed
        """
        file_path = str(file_path)

        # Check cache
        cache_key = (file_path, as_rgb)
        if cache_key in self._cache:
            # Move to end of cache order (most recently used)
            self._cache_order.remove(cache_key)
            self._cache_order.append(cache_key)
            return self._cache[cache_key]

        # Load image
        if not Path(file_path).exists():
            return None

        img = cv2.imread(file_path)
        if img is None:
            return None

        if as_rgb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Add to cache
        self._add_to_cache(cache_key, img)

        return img

    def _add_to_cache(self, key: tuple, img: np.ndarray) -> None:
        """Add image to cache, evicting oldest if necessary."""
        if len(self._cache) >= self._cache_size:
            # Evict oldest
            oldest_key = self._cache_order.pop(0)
            del self._cache[oldest_key]

        self._cache[key] = img
        self._cache_order.append(key)

    def clear_cache(self) -> None:
        """Clear the image cache."""
        self._cache.clear()
        self._cache_order.clear()

    def preload(self, file_paths: List[str], as_rgb: bool = True) -> None:
        """Preload multiple images into cache.

        Args:
            file_paths: List of image paths to preload
            as_rgb: If True, convert BGR to RGB
        """
        for path in file_paths:
            self.load(path, as_rgb)

    @staticmethod
    def get_image_size(file_path: str) -> Optional[Tuple[int, int]]:
        """Get image dimensions without loading full image.

        Args:
            file_path: Path to the image file

        Returns:
            (width, height) tuple or None if failed
        """
        if not Path(file_path).exists():
            return None

        img = cv2.imread(file_path)
        if img is None:
            return None

        h, w = img.shape[:2]
        return (w, h)

    @staticmethod
    def resize(img: np.ndarray, target_size: Tuple[int, int],
               keep_aspect: bool = True) -> np.ndarray:
        """Resize image to target size.

        Args:
            img: Input image
            target_size: (width, height) target size
            keep_aspect: If True, maintain aspect ratio (pad with black)

        Returns:
            Resized image
        """
        target_w, target_h = target_size
        h, w = img.shape[:2]

        if keep_aspect:
            # Calculate scale to fit within target
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)

            # Resize
            resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # Create padded output
            if len(img.shape) == 3:
                output = np.zeros((target_h, target_w, img.shape[2]), dtype=img.dtype)
            else:
                output = np.zeros((target_h, target_w), dtype=img.dtype)

            # Center the resized image
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            output[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

            return output
        else:
            return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def draw_box_2d(img: np.ndarray, bbox: np.ndarray,
                    color: Tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2,
                    label: Optional[str] = None) -> np.ndarray:
        """Draw a 2D bounding box on an image.

        Args:
            img: Input image (will be modified in place)
            bbox: [x_min, y_min, x_max, y_max]
            color: RGB color tuple
            thickness: Line thickness
            label: Optional label to draw above box

        Returns:
            Image with box drawn
        """
        x1, y1, x2, y2 = map(int, bbox)

        # Draw rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # Draw label if provided
        if label:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            font_thickness = 1

            # Get text size
            (text_w, text_h), baseline = cv2.getTextSize(
                label, font, font_scale, font_thickness
            )

            # Draw background rectangle for text
            cv2.rectangle(
                img,
                (x1, y1 - text_h - baseline - 4),
                (x1 + text_w + 4, y1),
                color,
                -1  # Filled
            )

            # Draw text
            cv2.putText(
                img, label,
                (x1 + 2, y1 - baseline - 2),
                font, font_scale,
                (255, 255, 255),  # White text
                font_thickness
            )

        return img

    @staticmethod
    def draw_boxes_2d(img: np.ndarray, boxes: List[dict],
                      class_colors: Optional[dict] = None) -> np.ndarray:
        """Draw multiple 2D bounding boxes on an image.

        Args:
            img: Input image (will be modified in place)
            boxes: List of dicts with 'bbox', 'class', optionally 'track_id'
            class_colors: Optional mapping of class names to RGB colors

        Returns:
            Image with boxes drawn
        """
        default_color = (0, 255, 0)

        for box_info in boxes:
            bbox = box_info.get('bbox')
            if bbox is None:
                continue

            class_name = box_info.get('class', '')
            track_id = box_info.get('track_id', '')

            # Get color
            if class_colors and class_name in class_colors:
                color = class_colors[class_name]
            else:
                color = default_color

            # Build label
            label = class_name
            if track_id:
                label = f"{label} [{track_id}]"

            ImageLoader.draw_box_2d(img, bbox, color, 2, label)

        return img


# Global loader instance for convenience
_default_loader = ImageLoader()


def load_image(file_path: str, as_rgb: bool = True) -> Optional[np.ndarray]:
    """Load an image file using the default loader.

    Args:
        file_path: Path to the image file
        as_rgb: If True, convert BGR to RGB

    Returns:
        Image as numpy array or None if failed
    """
    return _default_loader.load(file_path, as_rgb)


def get_image_size(file_path: str) -> Optional[Tuple[int, int]]:
    """Get image dimensions.

    Returns:
        (width, height) tuple or None
    """
    return ImageLoader.get_image_size(file_path)
