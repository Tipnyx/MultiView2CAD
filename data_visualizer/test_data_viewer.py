#!/usr/bin/env python3
"""
Test Data Viewer - PyQt5-based viewer for test data and model predictions.

This tool allows users to visualize test data from a dataset JSON file,
displaying four views (Front, Right, Top, FrontTopRight) on the left side,
and ground truth vs model prediction 3D models on the right side.

Usage:
1. Run the script: python test_data_viewer.py
2. Click "Load Dataset JSON" to select a dataset file (e.g., data/data_100000.json)
3. Click "Load Model Results" to select model results directory (proj_log/.../test_results)
4. Use Next/Previous buttons or arrow keys to navigate through test items

Requirements: PyQt5, numpy, h5py, PythonOCC, cadlib
TestDataViewer 主类现在专注于 UI 装配、数据加载和事件处理，将具体逻辑委托给上述子模块
"""

import sys
import os
import json

from PyQt5.QtWidgets import (
    QWidget, QFileDialog,
    QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QSplitter, QMessageBox, QSizePolicy
)
from PyQt5.QtCore import Qt, QEvent
from PyQt5.QtGui import QFont

# Allow imports from sibling modules and parent packages
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Suppress matplotlib DEBUG logging triggered by cadlib imports
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)

from data_visualizer.accuracy import compute_accuracy
from data_visualizer.display_svg import SVGDisplayManager
from data_visualizer.display_3d import Display3DManager


class TestDataViewer(QWidget):
    """Main viewer widget for test data visualization.

    Displays four SVG views on the left and two 3D models (GT + prediction)
    on the right. Supports keyboard navigation and accuracy computation.
    """

    def __init__(self):
        super().__init__()

        # Paths
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.base_dir, 'data')
        self.svg_root = os.path.join(self.data_dir, 'svg_raw')
        self.vec_root = os.path.join(self.data_dir, 'cad_vec')

        # Data state
        self.dataset_path = None
        self.test_items = []
        self.current_index = -1
        self.model_results_dir = None

        # Accuracy state
        self.current_gt_vec = None
        self.current_out_vec = None

        # Sub-modules
        self.svg_display = SVGDisplayManager()
        self.display_3d = Display3DManager()

        # Build UI
        self.init_ui()

    # ------------------------------------------------------------------
    #  UI construction
    # ------------------------------------------------------------------

    def init_ui(self):
        """Build the full user interface."""
        self.setWindowTitle("Test Data Viewer")
        self.setGeometry(100, 100, 1600, 900)

        # --- Left side: four SVG views ---
        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setSpacing(1)
        left_layout.setContentsMargins(0, 0, 0, 0)

        ## 视图标签
        views_label = QLabel("Four Views")
        views_label.setAlignment(Qt.AlignCenter)
        views_label.setFont(QFont("Arial", 12, QFont.Bold))
        views_label.setContentsMargins(0, 1, 0, 1)
        left_layout.addWidget(views_label)

        ## 网格布局
        from PyQt5.QtWidgets import QGridLayout
        grid_layout = QGridLayout()
        grid_layout.setSpacing(2)
        grid_layout.setContentsMargins(1, 1, 1, 1)
        self.svg_display.setup_views(grid_layout)
        left_layout.addLayout(grid_layout)

        left_widget.setLayout(left_layout)
        left_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # --- Right side: two 3D viewports ---
        right_widget = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setSpacing(1)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Ground Truth
        gt_widget = QWidget()
        gt_layout = QVBoxLayout()
        gt_layout.setSpacing(0)
        gt_layout.setContentsMargins(0, 0, 0, 0)
        gt_label = QLabel("Ground Truth")
        gt_label.setAlignment(Qt.AlignCenter)
        gt_label.setFont(QFont("Arial", 12, QFont.Bold))
        gt_label.setContentsMargins(0, 1, 0, 1)
        gt_layout.addWidget(gt_label)
        self.gt_model = QWidget()
        self.gt_model.setMinimumSize(400, 300)
        self.gt_model.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        gt_layout.addWidget(self.gt_model)
        gt_widget.setLayout(gt_layout)

        # Prediction
        pred_widget = QWidget()
        pred_layout = QVBoxLayout()
        pred_layout.setSpacing(0)
        pred_layout.setContentsMargins(0, 0, 0, 0)
        pred_label = QLabel("Model Prediction")
        pred_label.setAlignment(Qt.AlignCenter)
        pred_label.setFont(QFont("Arial", 12, QFont.Bold))
        pred_label.setContentsMargins(0, 1, 0, 1)
        pred_layout.addWidget(pred_label)
        self.pred_model = QWidget()
        self.pred_model.setMinimumSize(400, 300)
        self.pred_model.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        pred_layout.addWidget(self.pred_model)
        pred_widget.setLayout(pred_layout)

        # Init 3D canvases inside the container widgets
        self.display_3d.init(self.gt_model, self.pred_model, self)

        # Splitter for GT / Prediction
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(gt_widget)
        splitter.addWidget(pred_widget)
        splitter.setSizes([400, 400])

        right_layout.addWidget(splitter)
        right_widget.setLayout(right_layout)

        # --- Main horizontal splitter ---
        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.addWidget(left_widget)
        main_splitter.addWidget(right_widget)
        main_splitter.setSizes([700, 700])

        main_layout = QHBoxLayout()
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(main_splitter)

        # --- Bottom control bar ---
        control_widget = QWidget()
        control_widget.setContentsMargins(0, 0, 0, 0)
        control_widget.setFixedHeight(35)
        control_layout = QHBoxLayout()
        control_layout.setSpacing(3)
        control_layout.setContentsMargins(5, 0, 5, 0)

        self.load_dataset_btn = QPushButton("Load Dataset JSON")
        self.load_dataset_btn.clicked.connect(self.load_dataset)
        control_layout.addWidget(self.load_dataset_btn)

        self.load_model_results_btn = QPushButton("Load Model Results")
        self.load_model_results_btn.clicked.connect(self.load_model_results)
        control_layout.addWidget(self.load_model_results_btn)

        self.prev_btn = QPushButton("Previous")
        self.prev_btn.clicked.connect(self.prev_item)
        self.prev_btn.setEnabled(False)
        control_layout.addWidget(self.prev_btn)

        self.next_btn = QPushButton("Next")
        self.next_btn.clicked.connect(self.next_item)
        self.next_btn.setEnabled(False)
        control_layout.addWidget(self.next_btn)

        self.index_label = QLabel("No data loaded")
        control_layout.addWidget(self.index_label)

        self.status_label = QLabel("Ready")
        control_layout.addWidget(self.status_label)

        self.acc_label = QLabel("")
        self.acc_label.setStyleSheet("color: #2196F3; font-weight: bold; margin-left: 8px;")
        control_layout.addWidget(self.acc_label)

        control_widget.setLayout(control_layout)

        # --- Final vertical layout ---
        final_layout = QVBoxLayout()
        final_layout.setSpacing(0)
        final_layout.setContentsMargins(1, 1, 1, 1)
        final_layout.addLayout(main_layout)
        final_layout.addWidget(control_widget)
        self.setLayout(final_layout)

    # ------------------------------------------------------------------
    #  Data loading
    # ------------------------------------------------------------------

    def load_dataset(self):
        """Open a file dialog to select and load a dataset JSON file."""
        start_dir = self.data_dir if os.path.exists(self.data_dir) else ""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Dataset JSON File", start_dir, "JSON Files (*.json)"
        )

        if file_path:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)

                if "test" not in data:
                    QMessageBox.warning(self, "Error", "JSON file does not contain 'test' key")
                    return

                self.dataset_path = file_path
                self.test_items = data["train"]

                if not self.test_items:
                    QMessageBox.warning(self, "Error", "Test set is empty")
                    return

                self.current_index = 0
                self.prev_btn.setEnabled(True)
                self.next_btn.setEnabled(True)
                self.status_label.setText(f"Loaded {len(self.test_items)} test items")

                self.display_current_item()

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load dataset: {str(e)}")

    def load_model_results(self):
        """Open a directory dialog to select model results directory."""
        start_dir = os.path.join(self.base_dir, 'proj_log')
        if not os.path.exists(start_dir):
            start_dir = self.base_dir

        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Model Results Directory (proj_log/.../test_results)", start_dir
        )

        if dir_path:
            self.model_results_dir = dir_path
            self.status_label.setText(f"Model results: {os.path.basename(dir_path)}")

            if self.test_items and self.current_index >= 0:
                self.display_current_item()

    # ------------------------------------------------------------------
    #  Display orchestration
    # ------------------------------------------------------------------

    def display_current_item(self):
        """Display the current test item: SVGs, 3D models, and accuracy."""
        if self.current_index < 0 or self.current_index >= len(self.test_items):
            return

        test_item = self.test_items[self.current_index]
        self.setWindowTitle(
            f"Test Data Viewer - {test_item} [{self.current_index + 1}/{len(self.test_items)}]"
        )
        self.index_label.setText(
            f"Item {self.current_index + 1}/{len(self.test_items)}: {test_item}"
        )

        # Parse IDs
        if '/' in test_item:
            batch_id, model_id = test_item.split('/')
        else:
            batch_id = ""
            model_id = test_item

        # 1. Display four SVG views
        self.svg_display.display_four_views(self.svg_root, batch_id, model_id)

        # 2. Display 3D models, get loaded vectors
        gt_vec, out_vec = self.display_3d.display_models(
            self.vec_root, self.model_results_dir, batch_id, model_id
        )
        self.current_gt_vec = gt_vec
        self.current_out_vec = out_vec

        # 3. Compute and show accuracy
        self._update_accuracy()

        # Update navigation buttons
        self.prev_btn.setEnabled(self.current_index > 0)
        self.next_btn.setEnabled(self.current_index < len(self.test_items) - 1)

    def _update_accuracy(self):
        """Compute accuracy from loaded vectors and update the label."""
        if self.current_gt_vec is None or self.current_out_vec is None:
            self.acc_label.setText("")
            return

        cmd_acc, param_acc = compute_accuracy(self.current_gt_vec, self.current_out_vec)
        self.acc_label.setText(
            f"Cmd Acc: {cmd_acc:.2%}  |  Param Acc: {param_acc:.2%}"
        )

    # ------------------------------------------------------------------
    #  Navigation
    # ------------------------------------------------------------------

    def prev_item(self):
        """Navigate to the previous test item."""
        if not self.test_items or self.current_index <= 0:
            return
        self.current_index -= 1
        self.display_current_item()

    def next_item(self):
        """Navigate to the next test item."""
        if not self.test_items or self.current_index >= len(self.test_items) - 1:
            return
        self.current_index += 1
        self.display_current_item()

    # ------------------------------------------------------------------
    #  Qt event handling
    # ------------------------------------------------------------------

    def showEvent(self, event):
        """Handle window show: adjust 3D views."""
        super().showEvent(event)
        self.display_3d.handle_show_event()

    def resizeEvent(self, event):
        """Handle window resize: adjust both 3D and SVG views."""
        super().resizeEvent(event)
        self.display_3d.handle_resize_event()
        self.svg_display.resize_views()

    def keyPressEvent(self, event):
        """Keyboard shortcuts for navigation."""
        key = event.key()

        if key == Qt.Key_Left or key == Qt.Key_P:
            self.prev_item()
        elif key == Qt.Key_Right or key == Qt.Key_N:
            self.next_item()
        elif key == Qt.Key_Home:
            if self.test_items:
                self.current_index = 0
                self.display_current_item()
        elif key == Qt.Key_End:
            if self.test_items:
                self.current_index = len(self.test_items) - 1
                self.display_current_item()
        else:
            super().keyPressEvent(event)

    def eventFilter(self, watched, event):
        """Capture keyboard events from 3D canvases and redirect to main handler."""
        if event.type() == QEvent.KeyPress:
            if watched in [self.display_3d.gt_canvas, self.display_3d.pred_canvas]:
                self.keyPressEvent(event)
                return True
        return super().eventFilter(watched, event)



