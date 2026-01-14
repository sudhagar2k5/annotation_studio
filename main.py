#!/usr/bin/env python3
"""Multi-Sensor Annotation Studio - Entry Point

A cross-platform desktop annotation tool for wheelchair navigation
perception system with 4 cameras + 1 LiDAR.
"""

import sys
import argparse
from pathlib import Path


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Multi-Sensor Annotation Studio"
    )
    parser.add_argument(
        "--project", "-p",
        type=str,
        help="Path to project directory to open"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )

    args = parser.parse_args()

    # Import Qt after parsing args to avoid slow startup for --help
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt

    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    # Create application
    app = QApplication(sys.argv)
    app.setApplicationName("Annotation Studio")
    app.setOrganizationName("WheelchairNav")
    app.setApplicationVersion("0.1.0")

    # Import main window
    from src.ui.main_window import MainWindow
    from src.app import get_app

    # Initialize application controller
    studio = get_app()

    # Create main window
    window = MainWindow(studio)
    window.show()

    # Open project if specified
    if args.project:
        project_path = Path(args.project).resolve()
        if project_path.exists():
            studio.open_project(str(project_path))
        else:
            print(f"Warning: Project path not found: {project_path}")

    # Run event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
