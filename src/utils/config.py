"""Application configuration and settings."""

import json
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field, asdict


@dataclass
class ViewSettings:
    """Settings for visualization."""
    point_size: float = 2.0
    background_color: tuple = (0.1, 0.1, 0.1)
    show_grid: bool = True
    grid_size: float = 50.0
    grid_step: float = 1.0
    show_axes: bool = True
    box_line_width: int = 2
    show_labels: bool = True
    label_font_size: int = 10


@dataclass
class AnnotationSettings:
    """Settings for annotation behavior."""
    default_box_height: float = 1.8  # meters (person height)
    default_box_length: float = 0.6  # meters
    default_box_width: float = 0.6   # meters
    snap_to_ground: bool = True
    auto_project_2d: bool = True
    show_point_count: bool = True
    min_points_warning: int = 10


@dataclass
class KeyboardShortcuts:
    """Keyboard shortcuts configuration."""
    new_box: str = "N"
    delete: str = "Delete"
    save: str = "Ctrl+S"
    undo: str = "Ctrl+Z"
    redo: str = "Ctrl+Y"
    prev_frame: str = "A"
    next_frame: str = "D"
    toggle_bev: str = "B"
    focus_object: str = "F"
    toggle_annotations: str = "H"
    toggle_grid: str = "G"
    copy_to_next: str = "C"
    interpolate: str = "I"
    assign_track: str = "T"
    play_pause: str = "Space"


@dataclass
class AppConfig:
    """Main application configuration."""
    view: ViewSettings = field(default_factory=ViewSettings)
    annotation: AnnotationSettings = field(default_factory=AnnotationSettings)
    shortcuts: KeyboardShortcuts = field(default_factory=KeyboardShortcuts)

    # Window state
    window_width: int = 1600
    window_height: int = 900
    window_maximized: bool = False

    # Recent projects
    recent_projects: list = field(default_factory=list)
    max_recent_projects: int = 10

    # User preferences
    dark_theme: bool = True
    auto_save: bool = True
    auto_save_interval: int = 300  # seconds
    annotator_name: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "view": asdict(self.view),
            "annotation": asdict(self.annotation),
            "shortcuts": asdict(self.shortcuts),
            "window_width": self.window_width,
            "window_height": self.window_height,
            "window_maximized": self.window_maximized,
            "recent_projects": self.recent_projects,
            "max_recent_projects": self.max_recent_projects,
            "dark_theme": self.dark_theme,
            "auto_save": self.auto_save,
            "auto_save_interval": self.auto_save_interval,
            "annotator_name": self.annotator_name,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        """Create from dictionary."""
        config = cls()

        if "view" in data:
            config.view = ViewSettings(**data["view"])
        if "annotation" in data:
            config.annotation = AnnotationSettings(**data["annotation"])
        if "shortcuts" in data:
            config.shortcuts = KeyboardShortcuts(**data["shortcuts"])

        for key in ["window_width", "window_height", "window_maximized",
                    "recent_projects", "max_recent_projects", "dark_theme",
                    "auto_save", "auto_save_interval", "annotator_name"]:
            if key in data:
                setattr(config, key, data[key])

        return config


class ConfigManager:
    """Manages application configuration persistence."""

    def __init__(self, config_dir: Optional[str] = None):
        """Initialize config manager.

        Args:
            config_dir: Directory for config files. Defaults to user's app data.
        """
        if config_dir:
            self.config_dir = Path(config_dir)
        else:
            # Default to user's home directory
            self.config_dir = Path.home() / ".annotation_studio"

        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config_file = self.config_dir / "config.json"
        self._config: Optional[AppConfig] = None

    @property
    def config(self) -> AppConfig:
        """Get current configuration, loading if necessary."""
        if self._config is None:
            self._config = self.load()
        return self._config

    def load(self) -> AppConfig:
        """Load configuration from file."""
        if self.config_file.exists():
            try:
                with open(self.config_file, 'r') as f:
                    data = json.load(f)
                return AppConfig.from_dict(data)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"Warning: Could not load config: {e}")
                return AppConfig()
        return AppConfig()

    def save(self, config: Optional[AppConfig] = None) -> None:
        """Save configuration to file.

        Args:
            config: Config to save. If None, saves current config.
        """
        config = config or self._config or AppConfig()
        self._config = config

        with open(self.config_file, 'w') as f:
            json.dump(config.to_dict(), f, indent=2)

    def add_recent_project(self, project_path: str) -> None:
        """Add a project to recent projects list.

        Args:
            project_path: Path to the project
        """
        config = self.config

        # Remove if already exists
        if project_path in config.recent_projects:
            config.recent_projects.remove(project_path)

        # Add to front
        config.recent_projects.insert(0, project_path)

        # Trim to max size
        config.recent_projects = config.recent_projects[:config.max_recent_projects]

        self.save(config)

    def get_recent_projects(self) -> list:
        """Get list of recent project paths."""
        return self.config.recent_projects.copy()

    def reset_to_defaults(self) -> AppConfig:
        """Reset configuration to defaults.

        Returns:
            New default configuration
        """
        self._config = AppConfig()
        self.save()
        return self._config


# Global config manager instance
_config_manager: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    """Get the global config manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def get_config() -> AppConfig:
    """Get the current application configuration."""
    return get_config_manager().config


def save_config(config: Optional[AppConfig] = None) -> None:
    """Save the application configuration."""
    get_config_manager().save(config)
