"""Color definitions for annotation classes."""

from typing import Dict, Tuple, List
import numpy as np


# Class colors (RGB, 0-255)
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "pedestrian":    (255, 0, 0),      # Red
    "person_sitting": (255, 100, 100), # Light red
    "cyclist":       (0, 255, 0),      # Green
    "bicycle":       (100, 255, 100),  # Light green
    "dog":           (255, 165, 0),    # Orange
    "cart":          (255, 255, 0),    # Yellow
    "stroller":      (255, 0, 255),    # Magenta
    "bench":         (128, 128, 128),  # Gray
    "signboard":     (0, 255, 255),    # Cyan
    "bollard":       (128, 0, 128),    # Purple
}

# Default color for unknown classes
DEFAULT_COLOR = (200, 200, 200)  # Light gray

# Occlusion level colors (for visualization)
OCCLUSION_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 255, 0),    # Fully visible - Green
    1: (255, 255, 0),  # Partly occluded - Yellow
    2: (255, 165, 0),  # Largely occluded - Orange
    3: (255, 0, 0),    # Fully occluded - Red
}

# Selection and highlight colors
SELECTION_COLOR = (0, 120, 255)  # Blue
HOVER_COLOR = (100, 180, 255)    # Light blue
ERROR_COLOR = (255, 50, 50)      # Red


def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """Get RGB color for a class.

    Args:
        class_name: Name of the class

    Returns:
        (R, G, B) tuple with values 0-255
    """
    return CLASS_COLORS.get(class_name, DEFAULT_COLOR)


def get_class_color_float(class_name: str) -> Tuple[float, float, float]:
    """Get RGB color for a class as floats.

    Args:
        class_name: Name of the class

    Returns:
        (R, G, B) tuple with values 0.0-1.0
    """
    color = get_class_color(class_name)
    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)


def get_class_color_hex(class_name: str) -> str:
    """Get hex color string for a class.

    Args:
        class_name: Name of the class

    Returns:
        Hex color string like "#FF0000"
    """
    color = get_class_color(class_name)
    return f"#{color[0]:02X}{color[1]:02X}{color[2]:02X}"


def get_occlusion_color(occlusion_level: int) -> Tuple[int, int, int]:
    """Get RGB color for an occlusion level.

    Args:
        occlusion_level: 0-3

    Returns:
        (R, G, B) tuple with values 0-255
    """
    return OCCLUSION_COLORS.get(occlusion_level, DEFAULT_COLOR)


def blend_colors(color1: Tuple[int, int, int],
                 color2: Tuple[int, int, int],
                 alpha: float) -> Tuple[int, int, int]:
    """Blend two colors.

    Args:
        color1: First RGB color
        color2: Second RGB color
        alpha: Blend factor (0 = color1, 1 = color2)

    Returns:
        Blended RGB color
    """
    r = int(color1[0] * (1 - alpha) + color2[0] * alpha)
    g = int(color1[1] * (1 - alpha) + color2[1] * alpha)
    b = int(color1[2] * (1 - alpha) + color2[2] * alpha)
    return (r, g, b)


def darken_color(color: Tuple[int, int, int], factor: float = 0.7) -> Tuple[int, int, int]:
    """Darken a color.

    Args:
        color: RGB color
        factor: Darkening factor (0-1, lower = darker)

    Returns:
        Darkened RGB color
    """
    return (
        int(color[0] * factor),
        int(color[1] * factor),
        int(color[2] * factor)
    )


def lighten_color(color: Tuple[int, int, int], factor: float = 0.3) -> Tuple[int, int, int]:
    """Lighten a color.

    Args:
        color: RGB color
        factor: Lightening factor (0-1, higher = lighter)

    Returns:
        Lightened RGB color
    """
    return (
        int(color[0] + (255 - color[0]) * factor),
        int(color[1] + (255 - color[1]) * factor),
        int(color[2] + (255 - color[2]) * factor)
    )


def get_distinct_colors(n: int) -> List[Tuple[int, int, int]]:
    """Generate n visually distinct colors.

    Args:
        n: Number of colors needed

    Returns:
        List of RGB color tuples
    """
    colors = []
    for i in range(n):
        # Use HSV color space for even distribution
        hue = i / n
        # Convert HSV to RGB (saturation=0.8, value=0.9)
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.9)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


def depth_to_color(depth: float,
                   min_depth: float = 0.0,
                   max_depth: float = 50.0) -> Tuple[int, int, int]:
    """Convert depth value to color using jet colormap.

    Args:
        depth: Depth value
        min_depth: Minimum depth for mapping
        max_depth: Maximum depth for mapping

    Returns:
        RGB color tuple
    """
    # Normalize depth
    t = np.clip((depth - min_depth) / (max_depth - min_depth), 0, 1)

    # Jet-like colormap
    if t < 0.25:
        r = 0
        g = int(255 * (t / 0.25))
        b = 255
    elif t < 0.5:
        r = 0
        g = 255
        b = int(255 * (1 - (t - 0.25) / 0.25))
    elif t < 0.75:
        r = int(255 * ((t - 0.5) / 0.25))
        g = 255
        b = 0
    else:
        r = 255
        g = int(255 * (1 - (t - 0.75) / 0.25))
        b = 0

    return (r, g, b)


def intensity_to_color(intensity: float,
                       min_intensity: float = 0.0,
                       max_intensity: float = 255.0) -> Tuple[int, int, int]:
    """Convert LiDAR intensity to grayscale color.

    Args:
        intensity: Intensity value
        min_intensity: Minimum intensity for mapping
        max_intensity: Maximum intensity for mapping

    Returns:
        RGB color tuple (grayscale)
    """
    t = np.clip((intensity - min_intensity) / (max_intensity - min_intensity), 0, 1)
    v = int(255 * t)
    return (v, v, v)


# Qt-compatible color strings
QT_CLASS_COLORS = {
    class_name: f"rgb({r}, {g}, {b})"
    for class_name, (r, g, b) in CLASS_COLORS.items()
}
