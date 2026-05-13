"""SVGDisplayManager 管理四个 QGraphicsView 的场景创建、SVG 加载和视图调整"""

import os

from PyQt5.QtWidgets import QGraphicsScene, QGraphicsView, QLabel
from PyQt5.QtSvg import QGraphicsSvgItem
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPainter

from data_visualizer.file_utils import find_model_dir


class SVGDisplayManager:
    """Manages four SVG views: Front, Right, Top, FrontTopRight."""

    VIEW_NAMES = ["Front", "Right", "Top", "FrontTopRight"]

    def __init__(self):
        self.scenes = {}
        self.view_widgets = {}

    def setup_views(self, grid_layout):
        """Create four labeled QGraphicsView widgets in a 2x2 grid.

        Args:
            grid_layout: QGridLayout to populate with labels and views
        """
        for i, view_name in enumerate(self.VIEW_NAMES):
            scene = QGraphicsScene()
            self.scenes[view_name] = scene

            view = QGraphicsView()
            view.setScene(scene)
            view.setMinimumSize(400, 300)
            view.setRenderHint(QPainter.Antialiasing)
            view.setRenderHint(QPainter.SmoothPixmapTransform)

            row = i // 2
            col = i % 2

            label = QLabel(view_name)
            label.setAlignment(Qt.AlignCenter)
            label.setContentsMargins(0, 1, 0, 1)
            grid_layout.addWidget(label, row * 2, col)
            grid_layout.addWidget(view, row * 2 + 1, col)

            self.view_widgets[view_name] = view

    def display_four_views(self, svg_root, batch_id, model_id):
        """Load and display four SVG views for the given model.

        Args:
            svg_root: root directory containing SVG files
            batch_id: batch subdirectory name (may be empty)
            model_id: model identifier
        """
        for view_name in self.VIEW_NAMES:
            scene = self.scenes[view_name]
            scene.clear()

            if batch_id:
                svg_dir = os.path.join(svg_root, batch_id, model_id)
            else:
                svg_dir = find_model_dir(svg_root, model_id)

            if svg_dir and os.path.exists(svg_dir):
                filename = f"{model_id}_{view_name}.svg"
                file_path = os.path.join(svg_dir, filename)

                if os.path.exists(file_path):
                    item = QGraphicsSvgItem(file_path)
                    scene.addItem(item)

                    view_widget = self.view_widgets[view_name]
                    view_widget.fitInView(item, Qt.KeepAspectRatio)
                else:
                    print(f"SVG file not found: {file_path}")
            else:
                print(f"SVG directory not found for model: {model_id}")

    def resize_views(self):
        """Re-fit all views to their SVG items."""
        for view_name, view_widget in self.view_widgets.items():
            scene = self.scenes[view_name]
            items = scene.items()
            if items:
                view_widget.fitInView(items[0], Qt.KeepAspectRatio)

    def clear(self):
        """Clear all four SVG scenes."""
        for scene in self.scenes.values():
            scene.clear()
