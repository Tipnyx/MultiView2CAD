"""Display3DManager 管理两个 OCC 3D 画布的创建、H5 加载、形状渲染和适配"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import h5py

from PyQt5.QtWidgets import QWidget, QVBoxLayout, QSizePolicy
from PyQt5.QtCore import QTimer

# OCC backend must be loaded before importing qtViewer3d
os.environ['QT_API'] = 'pyqt5'
from OCC.Display.backend import load_backend
load_backend('qt-pyqt5')
from OCC.Display.qtDisplay import qtViewer3d

from cadlib.visualize import vec2CADsolid

from data_visualizer.file_utils import find_h5_file, find_model_results_file


class Display3DManager:
    """Manages two OCC 3D viewports: Ground Truth (top) and Prediction (bottom)."""

    def __init__(self):
        self.gt_canvas = None
        self.pred_canvas = None
        self.gt_display = None
        self.pred_display = None
        self.gt_widget = None
        self.pred_widget = None

    def init(self, gt_parent, pred_parent, event_filter):
        """Create OCC 3D canvases inside the given parent widgets.

        Args:
            gt_parent: parent QWidget for the ground truth canvas
            pred_parent: parent QWidget for the prediction canvas
            event_filter: QObject to install as event filter on both canvases
        """
        self.gt_widget = gt_parent
        self.pred_widget = pred_parent

        # Ground Truth
        gt_layout = QVBoxLayout(gt_parent)
        self.gt_canvas = qtViewer3d(gt_parent)
        self.gt_canvas.InitDriver()
        self.gt_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        gt_layout.addWidget(self.gt_canvas)
        self.gt_display = self.gt_canvas._display
        self.gt_canvas.installEventFilter(event_filter)

        # Prediction
        pred_layout = QVBoxLayout(pred_parent)
        self.pred_canvas = qtViewer3d(pred_parent)
        self.pred_canvas.InitDriver()
        self.pred_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        pred_layout.addWidget(self.pred_canvas)
        self.pred_display = self.pred_canvas._display
        self.pred_canvas.installEventFilter(event_filter)

    def clear(self):
        """Erase all shapes from both displays."""
        if self.gt_display is not None:
            self.gt_display.EraseAll()
        if self.pred_display is not None:
            self.pred_display.EraseAll()

    def display_models(self, vec_root, model_results_dir, batch_id, model_id):
        """Load and render 3D models for both GT and prediction.

        Tries model results H5 first, falls back to cad_vec for GT.

        Args:
            vec_root: root directory for cad_vec H5 files
            model_results_dir: directory containing model prediction results
            batch_id: batch subdirectory (may be empty)
            model_id: model identifier

        Returns:
            (gt_vec, out_vec): numpy arrays or None for each
        """
        gt_vec_data = None
        out_vec_data = None

        # 1. Try model results file first (has both gt_vec and out_vec)
        if model_results_dir:
            pred_h5_path = find_model_results_file(model_results_dir, model_id, batch_id)

            if pred_h5_path and os.path.exists(pred_h5_path):
                try:
                    with h5py.File(pred_h5_path, 'r') as fp:
                        if "gt_vec" in fp:
                            gt_vec_data = fp["gt_vec"][:].astype(np.float64)
                            print(f"Loaded gt_vec from model results: {pred_h5_path}")
                        else:
                            print(f"Key 'gt_vec' not found in model results: {pred_h5_path}")

                        if "out_vec" in fp:
                            out_vec_data = fp["out_vec"][:].astype(np.float64)
                            print(f"Loaded out_vec from model results: {pred_h5_path}")
                        else:
                            print(f"Key 'out_vec' not found in model results: {pred_h5_path}")

                except Exception as e:
                    print(f"Error reading data from {pred_h5_path}: {e}")

                # Render from loaded data
                if gt_vec_data is not None:
                    self._render_shape(gt_vec_data, self.gt_display)
                if out_vec_data is not None:
                    self._render_shape(out_vec_data, self.pred_display)

        # 2. Fallback: load GT from cad_vec
        if gt_vec_data is None:
            if batch_id:
                gt_h5_path = os.path.join(vec_root, batch_id, f"{model_id}.h5")
            else:
                gt_h5_path = find_h5_file(model_id, vec_root)

            if gt_h5_path and os.path.exists(gt_h5_path):
                gt_vec_data = self._load_and_render(gt_h5_path, self.gt_display, "vec")

        # 3. Fallback: load out_vec separately if not found yet
        if out_vec_data is None and model_results_dir:
            pred_h5_path = find_model_results_file(model_results_dir, model_id, batch_id)
            if pred_h5_path and os.path.exists(pred_h5_path):
                out_vec_data = self._load_and_render(pred_h5_path, self.pred_display, "out_vec")

        return gt_vec_data, out_vec_data

    def _load_and_render(self, h5_path, display_obj, vec_key="vec"):
        """Load a vector from H5 and render it as a 3D shape.

        Args:
            h5_path: path to the H5 file
            display_obj: OCC display object
            vec_key: dataset key to read

        Returns:
            numpy array of the loaded vector, or None on failure
        """
        try:
            with h5py.File(h5_path, 'r') as fp:
                if vec_key in fp:
                    vec = fp[vec_key][:].astype(np.float64)
                    self._render_shape(vec, display_obj)
                    return vec
                else:
                    print(f"Key '{vec_key}' not found in {h5_path}")
                    # Try alternative keys containing 'vec'
                    for key in fp.keys():
                        if 'vec' in key.lower():
                            vec = fp[key][:].astype(np.float64)
                            self._render_shape(vec, display_obj)
                            print(f"Using key '{key}' instead")
                            return vec
        except Exception as e:
            print(f"Error loading h5 model from {h5_path}: {e}")
        return None

    def _render_shape(self, vec, display_obj):
        """Render a CAD vector as a 3D shape on the given display."""
        try:
            shape = vec2CADsolid(vec)
            display_obj.EraseAll()
            display_obj.DisplayShape(shape, update=True)
            QTimer.singleShot(50, lambda: self._delayed_fit_all(display_obj))
        except Exception as e:
            print(f"Error rendering 3D model: {e}")

    def _delayed_fit_all(self, display_obj):
        """Delayed FitAll + Repaint for an OCC display."""
        if hasattr(display_obj, 'FitAll'):
            display_obj.FitAll()
        if hasattr(display_obj, 'Repaint'):
            display_obj.Repaint()

    def handle_show_event(self):
        """Adjust 3D views when window becomes visible."""
        if self.gt_display is not None:
            if hasattr(self.gt_canvas, 'resizeEvent'):
                self.gt_canvas.resizeEvent(None)
            if hasattr(self.gt_display, 'View'):
                self.gt_display.View.MustBeResized()
            QTimer.singleShot(100, lambda: self._delayed_fit_all(self.gt_display))

        if self.pred_display is not None:
            if hasattr(self.pred_canvas, 'resizeEvent'):
                self.pred_canvas.resizeEvent(None)
            if hasattr(self.pred_display, 'View'):
                self.pred_display.View.MustBeResized()
            QTimer.singleShot(100, lambda: self._delayed_fit_all(self.pred_display))

    def handle_resize_event(self):
        """Adjust 3D views when window is resized."""
        if self.gt_display is not None:
            self.gt_display.View.MustBeResized()
        if self.pred_display is not None:
            self.pred_display.View.MustBeResized()
