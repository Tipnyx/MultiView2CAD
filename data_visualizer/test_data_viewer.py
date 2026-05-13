#!/usr/bin/env python3
"""
Test Data Viewer - PyQt5-based viewer for test data and model predictions.

Usage:
1. Run: python test_data_viewer.py
2. Load Dataset: select a split JSON (e.g., data/train_val_test_split.json)
3. Load Model Results: select results directory (proj_log/.../test_results)
4. Navigate with prev/next/select buttons or arrow keys
5. Toggle prediction source with "Change Predict" button
"""

import sys
import os
import json
import logging

from PyQt5.QtWidgets import QApplication, QWidget, QFileDialog, QMessageBox
from PyQt5.QtCore import Qt, QEvent
from PyQt5 import uic

# Allow imports from parent package
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# Suppress matplotlib DEBUG logging triggered by cadlib imports
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('PyQt5.uic').setLevel(logging.WARNING)

from data_visualizer.accuracy import compute_accuracy
from data_visualizer.display_svg import SVGDisplayManager
from data_visualizer.display_3d import Display3DManager


class TestDataViewer(QWidget):
    """Main viewer: loads UI from test_data_viewer.ui, wires up logic."""

    def __init__(self):
        super().__init__()

        # Load UI from Qt Designer file
        ui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data_viewer.ui")
        uic.loadUi(ui_path, self)

        # ---- Paths ----
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.base_dir, "data")
        self.svg_root = os.path.join(self.data_dir, "svg_raw")
        self.vec_root = os.path.join(self.data_dir, "cad_vec")

        # ---- Data state ----
        self.dataset_path = None
        self.test_items = []        # list of "sub/model_id" strings
        self.current_index = -1
        self.model_results_dir = None
        self.data_section = "Test"   # "Train" or "Test"

        # ---- Loaded vectors for current item ----
        self.current_gt_vec = None       # GT cad vector
        self.current_out_vec = None      # SVG decode
        self.current_out_vec_ae = None   # CAD decode (z_cad baseline)

        # ---- Prediction display mode ----
        self.pred_mode = "svg"  # "svg" or "cad"

        # ---- Set up display sub-modules ----
        self._setup_svg_views()
        self._setup_3d()

        # ---- Connect button signals ----
        self._connect_signals()

        # ---- Update UI to reflect initial pred mode ----
        self._update_pred_mode_ui()

    # ------------------------------------------------------------------
    #  Sub-module setup
    # ------------------------------------------------------------------

    def _setup_svg_views(self):
        """Attach pre-existing QGraphicsView widgets to SVGDisplayManager."""
        view_map = {
            "Front":          self.front_view,
            "Right":          self.right_view,
            "Top":            self.top_view,
            "FrontTopRight":  self.front_top_right_view,
        }
        self.svg_display = SVGDisplayManager()
        self.svg_display.set_views(view_map)

    def _setup_3d(self):
        """Create OCC 3D canvases inside GT_model and Predict_model containers."""
        self.display_3d = Display3DManager()
        self.display_3d.init(self.GT_model, self.Predict_model, self)

    # ------------------------------------------------------------------
    #  Signal connections
    # ------------------------------------------------------------------

    def _connect_signals(self):
        self.prev_file_button.clicked.connect(self.prev_item)
        self.next_file_button.clicked.connect(self.next_item)
        self.select_file_button.clicked.connect(self.select_file)
        self.load_dataset_button.clicked.connect(self.load_dataset)
        self.load_model_results_button.clicked.connect(self.load_model_results)
        self.change_predict_button.clicked.connect(self.toggle_predict_source)

    # ------------------------------------------------------------------
    #  Prediction source toggle
    # ------------------------------------------------------------------

    def toggle_predict_source(self):
        """Switch prediction display between SVG decode and CAD decode."""
        self.pred_mode = "cad" if self.pred_mode == "svg" else "svg"
        self._update_pred_mode_ui()

        vec = (self.current_out_vec if self.pred_mode == "svg"
               else self.current_out_vec_ae)
        if vec is not None:
            self.display_3d.render_prediction(vec)
        else:
            self.display_3d.clear_prediction()
        self._update_accuracy()

    def _update_pred_mode_ui(self):
        label = "SVG VecZ Predict" if self.pred_mode == "svg" else "CAD VecZ Predict"
        self.pred_label.setText(label)

    # ------------------------------------------------------------------
    #  Data loading
    # ------------------------------------------------------------------

    def load_dataset(self):
        """Open split JSON, select data split based on model results dir name."""
        if self.model_results_dir is None:
            QMessageBox.warning(self, "Hint", "Please load model results first.")
            return

        # Infer split from model results directory name
        dir_name = os.path.basename(self.model_results_dir).lower()
        if "train" in dir_name:
            default_split = "train"
            self.data_section = "Train"
        else:
            default_split = "test"
            self.data_section = "Test"

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Split JSON", self.data_dir, "JSON Files (*.json)"
        )
        if not file_path:
            return

        try:
            with open(file_path, 'r') as f:
                data = json.load(f)

            if default_split not in data or not data[default_split]:
                QMessageBox.warning(
                    self, "Error",
                    f"Key '{default_split}' not found or empty in the JSON.\n"
                    f"Expected split based on model results dir: {self.model_results_dir}"
                )
                return

            items = data[default_split]
            self.dataset_path = file_path
            self.test_items = items
            self.current_index = 0
            self._update_section_label()
            self.display_current_item()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load dataset: {e}")

    def load_model_results(self):
        """Select model results directory (e.g., proj_log/.../test_results)."""
        start_dir = os.path.join(self.base_dir, "proj_log")
        if not os.path.exists(start_dir):
            start_dir = self.base_dir

        dir_path = QFileDialog.getExistingDirectory(
            self, "Select Model Results Directory", start_dir
        )
        if dir_path:
            self.model_results_dir = dir_path
            if self.test_items and self.current_index >= 0:
                self.display_current_item()

    def select_file(self):
        """Open an ad-hoc H5 file for viewing (bypasses dataset list).

        Accepts cad_vec H5 (contains 'vec') or model-results H5 (contains
        'gt_vec' / 'out_vec' / 'out_vec_ae').  Also tries to find SVGs
        by inspecting the file path.
        """
        start_dir = self.data_dir if os.path.exists(self.data_dir) else self.base_dir
        h5_path, _ = QFileDialog.getOpenFileName(
            self, "Select H5 File", start_dir, "H5 Files (*.h5)"
        )
        if not h5_path:
            return

        # Parse model_id and batch_id from path
        fname = os.path.basename(h5_path)
        model_id = os.path.splitext(fname)[0]
        parent_dir = os.path.basename(os.path.dirname(h5_path))
        # Try to guess batch_id — if parent looks like a batch dir (4 digits)
        batch_id = parent_dir if len(parent_dir) == 4 and parent_dir.isdigit() else ""

        # Display SVGs
        self.svg_display.display_four_views(self.svg_root, batch_id, model_id)

        # Load vectors from the selected H5
        import h5py
        gt_vec = None
        out_vec = None
        out_vec_ae = None

        try:
            with h5py.File(h5_path, 'r') as fp:
                for key in fp.keys():
                    if key == "gt_vec" or key == "vec":
                        gt_vec = fp[key][:]
                    elif key == "out_vec":
                        out_vec = fp[key][:]
                    elif key == "out_vec_ae":
                        out_vec_ae = fp[key][:]

            # Render GT
            if gt_vec is not None:
                self.display_3d.render_gt(gt_vec)

            # Store and render prediction
            self.current_gt_vec = gt_vec
            self.current_out_vec = out_vec
            self.current_out_vec_ae = out_vec_ae

            pred_vec = out_vec if self.pred_mode == "svg" else out_vec_ae
            if pred_vec is not None:
                self.display_3d.render_prediction(pred_vec)

            # Update info labels
            self.index_label.setText(f"Index:{model_id}.h5")
            self.dataset_section_label.setText("--")
            if gt_vec is not None:
                self.seq_len_label.setText(f"Seq Length : {gt_vec.shape[0]}")
            self._update_accuracy()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load H5: {e}")

    # ------------------------------------------------------------------
    #  Display orchestration
    # ------------------------------------------------------------------

    def display_current_item(self):
        """Display SVGs, 3D models, and info for the current dataset item."""
        if self.current_index < 0 or self.current_index >= len(self.test_items):
            return

        item = self.test_items[self.current_index]

        # Parse IDs
        if '/' in item:
            batch_id, model_id = item.split('/')
        else:
            batch_id, model_id = "", item

        # 1. SVGs
        self.svg_display.display_four_views(self.svg_root, batch_id, model_id)

        # 2. 3D models — returns all three vectors, renders GT only
        gt_vec, out_vec, out_vec_ae = self.display_3d.display_models(
            self.vec_root, self.model_results_dir, batch_id, model_id
        )
        self.current_gt_vec = gt_vec
        self.current_out_vec = out_vec
        self.current_out_vec_ae = out_vec_ae

        # 3. Render prediction based on current mode
        pred_vec = out_vec if self.pred_mode == "svg" else out_vec_ae
        if pred_vec is not None:
            self.display_3d.render_prediction(pred_vec)

        # 4. Update info labels
        self.index_label.setText(f"Index:{model_id}.h5")
        if gt_vec is not None:
            self.seq_len_label.setText(f"Seq Length : {gt_vec.shape[0]}")
        else:
            self.seq_len_label.setText("Seq Length : NaN")
        self._update_accuracy()

    def _update_accuracy(self):
        """Compute and display accuracy from the currently active prediction."""
        pred_vec = (self.current_out_vec if self.pred_mode == "svg"
                    else self.current_out_vec_ae)
        if self.current_gt_vec is None or pred_vec is None:
            self.cmd_acc_label.setText("Cmd Acc : NaN")
            self.param_acc_label.setText("Param Acc : NaN")
            return

        cmd_acc, param_acc = compute_accuracy(self.current_gt_vec, pred_vec)
        self.cmd_acc_label.setText(f"Cmd Acc : {cmd_acc:.2%}")
        self.param_acc_label.setText(f"Param Acc : {param_acc:.2%}")

    def _update_section_label(self):
        self.dataset_section_label.setText(self.data_section)

    # ------------------------------------------------------------------
    #  Navigation
    # ------------------------------------------------------------------

    def prev_item(self):
        if not self.test_items or self.current_index <= 0:
            return
        self.current_index -= 1
        self.display_current_item()

    def next_item(self):
        if not self.test_items or self.current_index >= len(self.test_items) - 1:
            return
        self.current_index += 1
        self.display_current_item()

    # ------------------------------------------------------------------
    #  Qt event handling
    # ------------------------------------------------------------------

    def showEvent(self, event):
        super().showEvent(event)
        self.display_3d.handle_show_event()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.display_3d.handle_resize_event()
        self.svg_display.resize_views()

    def keyPressEvent(self, event):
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
        """Redirect key events from 3D canvases to the main handler."""
        if event.type() == QEvent.KeyPress:
            if watched in [self.display_3d.gt_canvas, self.display_3d.pred_canvas]:
                self.keyPressEvent(event)
                return True
        return super().eventFilter(watched, event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = TestDataViewer()
    viewer.show()
    sys.exit(app.exec_())
