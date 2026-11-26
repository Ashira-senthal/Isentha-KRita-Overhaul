"""The Krita docker: a thin Qt front-end for the helper process.

Nothing 3D happens here. The docker owns a QLabel viewport, a few sliders and
a socket client. All rendering is done by the helper in its own venv.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:  # Krita 6
    from PyQt6 import QtCore, QtGui, QtWidgets
    from PyQt6.QtCore import Qt

    QT6 = True
except ImportError:  # Krita 5
    from PyQt5 import QtCore, QtGui, QtWidgets
    from PyQt5.QtCore import Qt

    QT6 = False

from krita import DockWidget, Krita

from . import canvas as canvas_mod
from .client import HelperClient, find_project_root

ORIENT_H = Qt.Orientation.Horizontal if QT6 else Qt.Horizontal
USER_ROLE = Qt.ItemDataRole.UserRole if QT6 else Qt.UserRole
ALIGN_CENTER = Qt.AlignmentFlag.AlignCenter if QT6 else Qt.AlignCenter
ALIGN_LEFT = Qt.AlignmentFlag.AlignLeft if QT6 else Qt.AlignLeft
SCROLL_OFF = Qt.ScrollBarPolicy.ScrollBarAlwaysOff if QT6 else Qt.ScrollBarAlwaysOff


def _log(message: str):
    print(f"[poseify] {message}")


class SliderRow(QtWidgets.QWidget):
    """Label + slider + live numeric label, in degrees or metres."""

    changed = QtCore.pyqtSignal(float)
    released = QtCore.pyqtSignal(float)

    def __init__(self, label, minimum, maximum, value=0.0, decimals=0, suffix="", parent=None):
        super().__init__(parent)
        self._decimals = decimals
        self._suffix = suffix
        self._scale = 10 ** decimals
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.name = QtWidgets.QLabel(label)
        self.name.setMinimumWidth(74)
        self.slider = QtWidgets.QSlider(ORIENT_H)
        self.slider.setRange(int(minimum * self._scale), int(maximum * self._scale))
        self.slider.setValue(int(value * self._scale))
        self.value_label = QtWidgets.QLabel(self._format(value))
        self.value_label.setMinimumWidth(52)
        self.value_label.setAlignment(ALIGN_CENTER)
        layout.addWidget(self.name)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value_label)
        self.slider.valueChanged.connect(self._on_changed)
        self.slider.sliderReleased.connect(self._on_released)

    def _format(self, raw):
        text = f"{raw / self._scale:.{self._decimals}f}"
        return f"{text}{self._suffix}"

    def _on_changed(self, raw):
        value = raw / self._scale
        self.value_label.setText(self._format(value))
        self.changed.emit(value)

    def _on_released(self):
        self.released.emit(self.value())

    def value(self) -> float:
        return self.slider.value() / self._scale

    def set_value(self, value: float, emit=False):
        blocked = self.slider.blockSignals(not emit)
        self.slider.setValue(int(round(value * self._scale)))
        self.slider.blockSignals(blocked)
        self.value_label.setText(self._format(value))

    def set_range(self, minimum, maximum):
        self.slider.setRange(int(minimum * self._scale), int(maximum * self._scale))


class ViewportLabel(QtWidgets.QLabel):
    orbit_drag = QtCore.pyqtSignal(float, float)
    pan_drag = QtCore.pyqtSignal(float, float)
    zoom_wheel = QtCore.pyqtSignal(float)
    double_clicked = QtCore.pyqtSignal()
    ik_press = QtCore.pyqtSignal(float, float)
    ik_drag = QtCore.pyqtSignal(float, float)
    ik_release = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(300, 240)
        self.setAlignment(ALIGN_CENTER)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet("background:#1b1b1b; color:#888;")
        self.setText("Press “Start 3D”")
        self._last = None
        self._button = None
        self.ik_mode = False
        self._ik_dragging = False

    def _ndc(self, pos):
        """Widget position -> NDC inside the displayed image (None if no image)."""
        pixmap = self.pixmap()
        if pixmap is None or pixmap.isNull():
            return None
        width, height = pixmap.width(), pixmap.height()
        if width <= 0 or height <= 0:
            return None
        left = (self.width() - width) / 2.0
        top = (self.height() - height) / 2.0
        return ((pos.x() - left) / width * 2.0 - 1.0,
                1.0 - (pos.y() - top) / height * 2.0)

    def mousePressEvent(self, event):
        pos = event.position() if QT6 else event.pos()
        left = Qt.MouseButton.LeftButton if QT6 else Qt.LeftButton
        if self.ik_mode and event.button() == left:
            ndc = self._ndc(pos)
            self._ik_dragging = True
            self._last = pos
            self._button = None
            self.setCursor(Qt.CursorShape.CrossCursor if QT6 else Qt.CrossCursor)
            if ndc is not None:
                self.ik_press.emit(*ndc)
            return
        self._last = pos
        self._button = event.button()
        if self._button == left:
            self.setCursor(Qt.CursorShape.ClosedHandCursor if QT6 else Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        pos = event.position() if QT6 else event.pos()
        if self._ik_dragging:
            ndc = self._ndc(pos)
            if ndc is not None:
                self.ik_drag.emit(*ndc)
            return
        if self._last is None:
            return
        dx, dy = pos.x() - self._last.x(), pos.y() - self._last.y()
        self._last = pos
        left = Qt.MouseButton.LeftButton if QT6 else Qt.LeftButton
        if self._button == left:
            self.orbit_drag.emit(dx, dy)
        else:
            self.pan_drag.emit(dx, dy)

    def mouseReleaseEvent(self, event):
        self._last = None
        self._button = None
        self.unsetCursor()
        if self._ik_dragging:
            self._ik_dragging = False
            self.ik_release.emit()

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta:
            self.zoom_wheel.emit(0.9 if delta > 0 else 1.1)


class Mannequin3DDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Mannequin")
        self.root = find_project_root()
        self.client = HelperClient(self.root) if self.root else None
        self._settings = {}
        self._camera = {}
        self._light = {}
        self._model = {}
        self._proportions = {"height": 1.0, "limb_length": 1.0, "bulk": 1.0}
        self._proportion_bounds = {}
        self._ik_chain = None
        self._ik_joint = "tip"
        self._ik_poles = {}
        self._ik_depth = 0.0
        self._ik_press_ndc = None
        self._ik_anchors = {}
        self._limits = {}
        self._pose = {}
        self._joint_rows = {}
        self._current_joint = None
        self._updating = False
        self._layer_name = "3D Mannequin"
        self._frame_pending_canvas = False
        self._last_frame = None
        self._selftest = os.environ.get("POSEIFY_SELFTEST") == "1"
        self._selftest_results = {}
        self._preview_frames = 0
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(30)
        self._preview_timer.timeout.connect(self._flush_preview)
        self._dirty_preview = False
        self._orbit_accum = [0.0, 0.0]
        self._pan_accum = [0.0, 0.0]
        self._input_timer = QtCore.QTimer(self)
        self._input_timer.setSingleShot(True)
        self._input_timer.setInterval(16)
        self._input_timer.timeout.connect(self._flush_input)

        self._build_ui()
        self._load_settings()
        self._wire_client()

        if self.client is None:
            self._set_status("Could not find the project folder (config/settings.json).", error=True)
        else:
            QtCore.QTimer.singleShot(150, self._autostart)

    # ------------------------------------------------------------------- setup
    def _load_settings(self):
        if not self.root:
            return
        try:
            self._settings = json.loads((self.root / "config" / "settings.json").read_text())
            self._camera = dict(self._settings.get("camera", {}))
            self._light = dict(self._settings.get("light", {}))
            self._model = dict(self._settings.get("model_transform", {}))
            self._layer_name = self._settings.get("layer", {}).get("name", "3D Mannequin")
            self.layer_name_edit.setText(self._layer_name)
            self._sync_camera_ui()
            self._sync_light_ui()
            self._sync_model_ui()
            final = self._settings.get("final", {})
            self.width_spin.setValue(int(final.get("width", 1400)))
            self.height_spin.setValue(int(final.get("height", 1800)))
        except (OSError, json.JSONDecodeError) as exc:
            self._set_status(f"Could not read config/settings.json: {exc}", error=True)

    def _autostart(self):
        if os.environ.get("POSEIFY_NO_AUTOSTART") == "1":
            return
        self._start_helper()

    def _wire_client(self):
        if self.client is None:
            return
        self.client.status_changed.connect(lambda text: self._set_status(text))
        self.client.ready.connect(self._on_ready)
        self.client.frame_ready.connect(self._on_frame)
        self.client.failed.connect(lambda msg: self._set_status(msg, error=True))
        self.client.pose_replaced.connect(self._apply_pose_from_helper)
        self.client.joints_changed.connect(self._merge_pose_from_helper)
        self.client.joint_updated.connect(self._on_joint_updated)
        self.client.camera_changed.connect(self._on_camera_changed)
        self.client.light_changed.connect(self._on_light_changed)
        self.client.model_changed.connect(self._on_model_changed)
        self.client.proportions_changed.connect(self._on_proportions_changed)
        self.client.ik_result.connect(self._on_ik_result)
        self.client.ik_pick.connect(self._on_ik_pick)

    def _build_ui(self):
        body = QtWidgets.QWidget()
        outer = QtWidgets.QVBoxLayout(body)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        # ---- status row
        status_row = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("Not started")
        self.status_label.setWordWrap(True)
        self.start_button = QtWidgets.QPushButton("Start 3D")
        self.start_button.clicked.connect(self._start_helper)
        self.restart_button = QtWidgets.QPushButton("Restart helper")
        self.restart_button.clicked.connect(self._restart_helper)
        self.restart_button.setEnabled(False)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.start_button)
        status_row.addWidget(self.restart_button)
        outer.addLayout(status_row)

        # ---- viewport
        self.viewport = ViewportLabel()
        self.viewport.orbit_drag.connect(self._on_orbit_drag)
        self.viewport.pan_drag.connect(self._on_pan_drag)
        self.viewport.zoom_wheel.connect(self._on_zoom)
        self.viewport.double_clicked.connect(self._reset_camera)
        outer.addWidget(self.viewport, 1)

        hint = QtWidgets.QLabel(
            "Drag: orbit   ·   Right/middle drag: pan   ·   Wheel: zoom   ·   Double-click: reset camera"
            "\nIK mode (Pose tab): left-drag a hand, foot or head to pull it; drag an elbow or knee to steer it."
        )
        hint.setStyleSheet("color:#888; font-size:11px;")
        hint.setWordWrap(True)
        outer.addWidget(hint)

        # ---- tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_pose_tab(), "Pose")
        self.tabs.addTab(self._build_camera_tab(), "Camera")
        self.tabs.addTab(self._build_light_tab(), "Light")
        self.tabs.addTab(self._build_model_tab(), "Model")
        self.tabs.addTab(self._build_canvas_tab(), "Canvas")
        outer.addWidget(self.tabs)

        self.setWidget(body)

    # --------------------------------------------------------------- Pose tab
    def _build_pose_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)

        split = QtWidgets.QHBoxLayout()
        self.joint_tree = QtWidgets.QTreeWidget()
        self.joint_tree.setHeaderLabels(["Joint"])
        self.joint_tree.setMinimumWidth(190)
        self.joint_tree.setMaximumWidth(260)
        self.joint_tree.currentItemChanged.connect(self._on_joint_selected)
        split.addWidget(self.joint_tree, 1)

        right = QtWidgets.QVBoxLayout()
        self.rotation_box = QtWidgets.QGroupBox("Rotation (bone-local degrees)")
        rl = QtWidgets.QVBoxLayout(self.rotation_box)
        self.rot_rows = {}
        for axis in ("X", "Y", "Z"):
            row = SliderRow(f"{axis} rotation", -180, 180, 0, decimals=0, suffix="°")
            row.changed.connect(lambda v, a=axis: self._on_rotation_changed(a, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.rot_rows[axis] = row
            rl.addWidget(row)
        self.rot_info = QtWidgets.QLabel("Select a joint")
        self.rot_info.setStyleSheet("color:#888; font-size:11px;")
        rl.addWidget(self.rot_info)
        right.addWidget(self.rotation_box)

        trans_box = QtWidgets.QGroupBox("Root translation (metres)")
        tl = QtWidgets.QVBoxLayout(trans_box)
        self.trans_rows = {}
        for axis in ("X", "Y", "Z"):
            row = SliderRow(f"{axis} offset", -2.5, 2.5, 0, decimals=2, suffix=" m")
            row.changed.connect(lambda v, a=axis: self._on_translation_changed(a, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.trans_rows[axis] = row
            tl.addWidget(row)
        right.addWidget(trans_box)

        presets = QtWidgets.QGroupBox("Hands")
        pl = QtWidgets.QHBoxLayout(presets)
        for name, label in (("open", "Open"), ("relaxed", "Relax"), ("fist", "Fist"), ("point", "Point")):
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(lambda _c=False, n=name: self._apply_finger_preset(n))
            pl.addWidget(btn)
        right.addWidget(presets)

        ik_box = QtWidgets.QGroupBox("Drag joints (IK)")
        ikl = QtWidgets.QVBoxLayout(ik_box)
        self.ik_mode_check = QtWidgets.QCheckBox(
            "Viewport drag pulls hands, feet, head, chest, fingers, or steers elbows/knees")
        self.ik_mode_check.toggled.connect(self._on_ik_mode_toggled)
        ikl.addWidget(self.ik_mode_check)
        self.ik_depth_row = SliderRow("Drag depth", -0.6, 0.6, 0.0, decimals=2, suffix=" m")
        self.ik_depth_row.changed.connect(self._on_ik_depth_changed)
        ikl.addWidget(self.ik_depth_row)
        ik_hint = QtWidgets.QLabel(
            "Grab a hand/foot/head/chest to pull it there; grab an elbow or knee to swing "
            "the bend around without moving the hand/foot. Drag depth moves the drag plane "
            "towards or away from the camera. Joint limits always apply."
        )
        ik_hint.setWordWrap(True)
        ik_hint.setStyleSheet("color:#888; font-size:11px;")
        ikl.addWidget(ik_hint)
        right.addWidget(ik_box)

        actions = QtWidgets.QHBoxLayout()
        self.mirror_lr = QtWidgets.QPushButton("Mirror L→R")
        self.mirror_lr.clicked.connect(lambda: self._mirror("l"))
        self.mirror_rl = QtWidgets.QPushButton("Mirror R→L")
        self.mirror_rl.clicked.connect(lambda: self._mirror("r"))
        self.reset_pose_button = QtWidgets.QPushButton("Reset pose")
        self.reset_pose_button.clicked.connect(self._reset_pose)
        actions.addWidget(self.mirror_lr)
        actions.addWidget(self.mirror_rl)
        actions.addWidget(self.reset_pose_button)
        right.addLayout(actions)

        files = QtWidgets.QHBoxLayout()
        self.save_pose_button = QtWidgets.QPushButton("Save pose…")
        self.save_pose_button.clicked.connect(self._save_pose)
        self.load_pose_button = QtWidgets.QPushButton("Load pose…")
        self.load_pose_button.clicked.connect(self._load_pose)
        files.addWidget(self.save_pose_button)
        files.addWidget(self.load_pose_button)
        right.addLayout(files)
        right.addStretch(1)

        split.addLayout(right, 2)
        layout.addLayout(split)
        return page

    # ------------------------------------------------------------- Camera tab
    def _build_camera_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.cam_rows = {}
        specs = [
            ("yaw", "Orbit yaw", -180, 180, 1, "°"),
            ("pitch", "Orbit pitch", -88, 88, 1, "°"),
            ("distance", "Distance", 0.5, 12.0, 2, " m"),
            ("fov", "Field of view", 8, 90, 1, "°"),
            ("roll", "Roll / tilt", -60, 60, 1, "°"),
            ("height", "Height", -1.5, 1.5, 2, " m"),
        ]
        for key, label, lo, hi, dec, suffix in specs:
            row = SliderRow(label, lo, hi, 0, decimals=dec, suffix=suffix)
            row.changed.connect(lambda v, k=key: self._on_camera_slider(k, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.cam_rows[key] = row
            layout.addWidget(row)
        buttons = QtWidgets.QHBoxLayout()
        reset = QtWidgets.QPushButton("Reset camera")
        reset.clicked.connect(self._reset_camera)
        buttons.addWidget(reset)
        buttons.addStretch(1)
        self.software_note = QtWidgets.QLabel("")
        self.software_note.setStyleSheet("color:#c98a00; font-size:11px;")
        buttons.addWidget(self.software_note)
        layout.addLayout(buttons)
        layout.addStretch(1)
        return page

    # -------------------------------------------------------------- Light tab
    def _build_light_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.light_rows = {}
        specs = [
            ("azimuth", "Azimuth", -180, 180, 1, "°"),
            ("elevation", "Elevation", -89, 89, 1, "°"),
            ("intensity", "Intensity", 0.0, 3.0, 2, ""),
            ("ambient", "Ambient", 0.0, 1.0, 2, ""),
        ]
        for key, label, lo, hi, dec, suffix in specs:
            row = SliderRow(label, lo, hi, 0, decimals=dec, suffix=suffix)
            row.changed.connect(lambda v, k=key: self._on_light_slider(k, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.light_rows[key] = row
            layout.addWidget(row)

        colour_row = QtWidgets.QHBoxLayout()
        self.light_colour_button = QtWidgets.QPushButton("Light colour…")
        self.light_colour_button.clicked.connect(self._pick_light_colour)
        self.model_colour_button = QtWidgets.QPushButton("Model colour…")
        self.model_colour_button.clicked.connect(self._pick_model_colour)
        colour_row.addWidget(self.light_colour_button)
        colour_row.addWidget(self.model_colour_button)
        layout.addLayout(colour_row)
        layout.addStretch(1)
        return page

    # -------------------------------------------------------------- Model tab
    def _build_model_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.model_rot_rows = {}
        for axis in ("X", "Y", "Z"):
            row = SliderRow(f"Rotate {axis}", -180, 180, 0, decimals=0, suffix="°")
            row.changed.connect(lambda v, a=axis: self._on_model_rotation(a, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.model_rot_rows[axis] = row
            layout.addWidget(row)
        self.model_offset_rows = {}
        for axis in ("X", "Y", "Z"):
            row = SliderRow(f"Move {axis}", -2.0, 2.0, 0, decimals=2, suffix=" m")
            row.changed.connect(lambda v, a=axis: self._on_model_offset(a, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.model_offset_rows[axis] = row
            layout.addWidget(row)
        self.scale_row = SliderRow("Scale", 0.5, 2.0, 1.0, decimals=2, suffix="×")
        self.scale_row.changed.connect(self._on_model_scale)
        self.scale_row.released.connect(lambda _v: self._request_canvas())
        layout.addWidget(self.scale_row)
        reset = QtWidgets.QPushButton("Reset model transform")
        reset.clicked.connect(self._reset_model)
        layout.addWidget(reset)

        proportions = QtWidgets.QGroupBox("Body proportions (1.00 = original model)")
        pl = QtWidgets.QVBoxLayout(proportions)
        self.proportion_rows = {}
        specs = [
            ("height", "Height", 0.75, 1.3),
            ("limb_length", "Limb length", 0.7, 1.35),
            ("bulk", "Bulk", 0.7, 1.4),
        ]
        for key, label, lo, hi in specs:
            row = SliderRow(label, lo, hi, 1.0, decimals=2, suffix="×")
            row.changed.connect(lambda v, k=key: self._on_proportion_slider(k, v))
            row.released.connect(lambda _v: self._request_canvas())
            self.proportion_rows[key] = row
            pl.addWidget(row)
        proportion_buttons = QtWidgets.QHBoxLayout()
        reset_proportions = QtWidgets.QPushButton("Reset proportions")
        reset_proportions.clicked.connect(self._reset_proportions)
        proportion_buttons.addWidget(reset_proportions)
        self.proportion_note = QtWidgets.QLabel(
            "Height scales the whole figure vertically and keeps the feet on the ground; "
            "limb length lengthens arms and legs; bulk widens the body."
        )
        self.proportion_note.setWordWrap(True)
        self.proportion_note.setStyleSheet("color:#888; font-size:11px;")
        pl.addWidget(self.proportion_note)
        pl.addLayout(proportion_buttons)
        layout.addWidget(proportions)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------- Canvas tab
    def _build_canvas_tab(self):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)

        size_row = QtWidgets.QHBoxLayout()
        self.width_spin = QtWidgets.QSpinBox()
        self.width_spin.setRange(64, 4096)
        self.width_spin.setValue(1400)
        self.height_spin = QtWidgets.QSpinBox()
        self.height_spin.setRange(64, 4096)
        self.height_spin.setValue(1800)
        use_canvas = QtWidgets.QPushButton("Use canvas size")
        use_canvas.clicked.connect(self._use_canvas_size)
        size_row.addWidget(QtWidgets.QLabel("Render size"))
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QtWidgets.QLabel("×"))
        size_row.addWidget(self.height_spin)
        size_row.addWidget(use_canvas)
        layout.addLayout(size_row)

        mode_row = QtWidgets.QHBoxLayout()
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["shaded", "silhouette", "depth", "normal"])
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        mode_row.addWidget(QtWidgets.QLabel("Render mode"))
        mode_row.addWidget(self.mode_combo, 1)
        layout.addLayout(mode_row)

        layer_row = QtWidgets.QHBoxLayout()
        self.layer_name_edit = QtWidgets.QLineEdit("3D Mannequin")
        self.layer_name_edit.editingFinished.connect(self._on_layer_name_changed)
        layer_row.addWidget(QtWidgets.QLabel("Layer"))
        layer_row.addWidget(self.layer_name_edit, 1)
        layout.addLayout(layer_row)

        self.auto_update = QtWidgets.QCheckBox("Update the layer when a slider is released")
        self.auto_update.setChecked(True)
        layout.addWidget(self.auto_update)

        buttons = QtWidgets.QHBoxLayout()
        self.send_button = QtWidgets.QPushButton("Send to canvas")
        self.send_button.clicked.connect(self._request_canvas)
        self.clear_button = QtWidgets.QPushButton("Clear layer")
        self.clear_button.clicked.connect(self._clear_layer)
        self.new_doc_button = QtWidgets.QPushButton("New document")
        self.new_doc_button.clicked.connect(self._new_document)
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.clear_button)
        buttons.addWidget(self.new_doc_button)
        layout.addLayout(buttons)

        note = QtWidgets.QLabel(
            "The mannequin lives on its own layer. Re-rendering replaces that layer's pixels, "
            "so paint on a layer above it. Canvas updates happen on slider release, not on every tick."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#888; font-size:11px;")
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    # -------------------------------------------------------------- lifecycle
    def _set_status(self, text: str, error: bool = False):
        self.status_label.setText(text)
        self.status_label.setStyleSheet("color:#d9534f;" if error else "color:#888;")
        if error:
            _log(text)

    def _start_helper(self):
        if self.client is None:
            return
        if self.client.is_running:
            return
        self.start_button.setEnabled(False)
        self.restart_button.setEnabled(True)
        self.viewport.setText("Starting 3D helper…")
        self.client.start()

    def _restart_helper(self):
        if self.client is None:
            return
        self.viewport.setText("Restarting 3D helper…")
        self.client.restart()

    def _on_ready(self, info: dict):
        self.start_button.setEnabled(False)
        self.restart_button.setEnabled(True)
        self._limits = info.get("limits", {})
        self._pose = info.get("pose", {})
        if info.get("software_rendering"):
            self.software_note.setText("Software rendering: lower frame rates")
        if self._selftest:
            self._selftest_results["software_rendering"] = bool(info.get("software_rendering"))
            self._selftest_results["gl_renderer"] = info.get("renderer")
        self._populate_joint_tree(info.get("joints", []), info.get("groups", {}))
        self._camera = info.get("camera", self._camera)
        self._light = info.get("light", self._light)
        self._model = info.get("model_transform", self._model)
        self._proportions = info.get("proportions", self._proportions)
        self._proportion_bounds = info.get("proportion_bounds", {})
        self._ik_anchors = info.get("ik_anchors", {}) or {}
        self._sync_camera_ui()
        self._sync_proportions_ui()
        self._sync_light_ui()
        self._sync_model_ui()
        self._apply_pose_from_helper(self._pose)
        self.request_preview()
        if self._selftest:
            QtCore.QTimer.singleShot(300, self._run_selftest)

    # ---------------------------------------------------------------- framing
    def _populate_joint_tree(self, joints, groups):
        self.joint_tree.clear()
        by_name = set(joints)
        finger_groups = {}
        remaining = set(joints)
        for group_name, names in groups.items():
            present = [n for n in names if n in by_name]
            if not present:
                continue
            parent = QtWidgets.QTreeWidgetItem([group_name.replace("_", " ").title()])
            self.joint_tree.addTopLevelItem(parent)
            for name in present:
                item = QtWidgets.QTreeWidgetItem([name.replace("_", " ").title()])
                item.setData(0, USER_ROLE, name)
                parent.addChild(item)
                remaining.discard(name)
        for name in sorted(remaining):
            hand = name.rsplit("_", 1)[-1]
            finger_groups.setdefault(hand, []).append(name)
        for hand in ("l", "r"):
            names = finger_groups.get(hand, [])
            if not names:
                continue
            parent = QtWidgets.QTreeWidgetItem([f"Fingers ({hand.upper()})"])
            self.joint_tree.addTopLevelItem(parent)
            for name in names:
                item = QtWidgets.QTreeWidgetItem([name.replace("_", " ").title()])
                item.setData(0, USER_ROLE, name)
                parent.addChild(item)
        self.joint_tree.expandAll()

    def _on_joint_selected(self, current, _previous):
        if current is None:
            return
        name = current.data(0, USER_ROLE)
        if not name:
            return
        self._current_joint = name
        self._refresh_rotation_rows()

    def _refresh_rotation_rows(self):
        name = self._current_joint
        if not name or name not in self._limits:
            return
        limits = self._limits[name]
        rotation = self._pose.get(name, {}).get("rotation", [0, 0, 0])
        self._updating = True
        try:
            for axis, value in zip(("X", "Y", "Z"), rotation):
                row = self.rot_rows[axis]
                row.set_range(limits["min"]["XYZ".index(axis)], limits["max"]["XYZ".index(axis)])
                row.set_value(value)
            self.rot_info.setText(f"{name}   limits X[{limits['min'][0]:.0f},{limits['max'][0]:.0f}] "
                                  f"Y[{limits['min'][1]:.0f},{limits['max'][1]:.0f}] "
                                  f"Z[{limits['min'][2]:.0f},{limits['max'][2]:.0f}]")
            trans = self._pose.get(name, {}).get("translation", [0, 0, 0])
            for axis, value in zip(("X", "Y", "Z"), trans):
                self.trans_rows[axis].set_value(value)
            is_root = name in ("hips", "root")
            self.translation_enabled(is_root)
        finally:
            self._updating = False

    def translation_enabled(self, enabled: bool):
        for row in self.trans_rows.values():
            row.setEnabled(enabled)

    # ------------------------------------------------------------------ input
    def _schedule_preview(self):
        self._dirty_preview = True
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _flush_preview(self):
        if not self._dirty_preview or self.client is None:
            return
        self._dirty_preview = False
        self.request_preview()

    def request_preview(self):
        if self.client is None or not self.client.is_ready:
            return
        self.client.request_preview({"mode": self.mode_combo.currentText()})

    def _request_canvas(self):
        if not self.auto_update.isChecked() or self.client is None or not self.client.is_ready:
            return
        document = Krita.instance().activeDocument()
        if document is None:
            self._set_status("No document open — press “New document” in the Canvas tab.", error=True)
            return
        self._frame_pending_canvas = True
        self.client.request_final(self.width_spin.value(), self.height_spin.value(),
                                  self.mode_combo.currentText())

    def _on_rotation_changed(self, axis, value):
        if self._updating or not self._current_joint or self.client is None:
            return
        self._pose.setdefault(self._current_joint, {"rotation": [0, 0, 0], "translation": [0, 0, 0]})
        rotation = list(self._pose[self._current_joint].get("rotation", [0, 0, 0]))
        rotation["XYZ".index(axis)] = value
        self._pose[self._current_joint]["rotation"] = rotation
        self.client.send({"type": "set_joint", "name": self._current_joint, "rotation": rotation})
        self._schedule_preview()

    def _on_translation_changed(self, axis, value):
        if self._updating or self._current_joint not in ("hips", "root") or self.client is None:
            return
        self._pose.setdefault(self._current_joint, {"rotation": [0, 0, 0], "translation": [0, 0, 0]})
        translation = list(self._pose[self._current_joint].get("translation", [0, 0, 0]))
        translation["XYZ".index(axis)] = value
        self._pose[self._current_joint]["translation"] = translation
        self.client.send({"type": "set_joint", "name": self._current_joint, "translation": translation})
        self._schedule_preview()

    def _on_camera_slider(self, key, value):
        if self._updating or self.client is None:
            return
        mapping = {"yaw": "yaw_deg", "pitch": "pitch_deg", "distance": "distance",
                   "fov": "fov_deg", "roll": "roll_deg", "height": "height"}
        self._camera[mapping[key]] = value
        self.client.send({"type": "set_camera", "camera": {mapping[key]: value}})
        self._schedule_preview()

    def _on_light_slider(self, key, value):
        if self._updating or self.client is None:
            return
        mapping = {"azimuth": "azimuth_deg", "elevation": "elevation_deg",
                   "intensity": "intensity", "ambient": "ambient"}
        self._light[mapping[key]] = value
        self.client.send({"type": "set_light", "light": {mapping[key]: value}})
        self._schedule_preview()

    def _on_model_rotation(self, axis, value):
        if self._updating or self.client is None:
            return
        rotation = list(self._model.get("rotation_deg", [0, 0, 0]))
        rotation["XYZ".index(axis)] = value
        self._model["rotation_deg"] = rotation
        self.client.send({"type": "set_model", "model_transform": {"rotation_deg": rotation}})
        self._schedule_preview()

    def _on_model_offset(self, axis, value):
        if self._updating or self.client is None:
            return
        offset = list(self._model.get("offset", [0, 0, 0]))
        offset["XYZ".index(axis)] = value
        self._model["offset"] = offset
        self.client.send({"type": "set_model", "model_transform": {"offset": offset}})
        self._schedule_preview()

    def _on_model_scale(self, value):
        if self._updating or self.client is None:
            return
        self._model["scale"] = value
        self.client.send({"type": "set_model", "model_transform": {"scale": value}})
        self._schedule_preview()

    def _on_proportion_slider(self, key, value):
        if self._updating or self.client is None or not self.client.is_ready:
            return
        self._proportions[key] = value
        self.client.send({"type": "set_proportions", "proportions": {key: value}})
        self._schedule_preview()

    def _reset_proportions(self):
        defaults = {"height": 1.0, "limb_length": 1.0, "bulk": 1.0}
        self._proportions = dict(defaults)
        if self.client is not None and self.client.is_ready:
            self.client.send({"type": "set_proportions", "proportions": defaults})
        self._sync_proportions_ui()
        self._schedule_preview()
        self._request_canvas()

    def _on_mode_changed(self, mode):
        self._schedule_preview()

    # ------------------------------------------------------------- viewport
    def _on_orbit_drag(self, dx, dy):
        self._orbit_accum[0] += dx
        self._orbit_accum[1] += dy
        if not self._input_timer.isActive():
            self._input_timer.start()

    def _on_pan_drag(self, dx, dy):
        self._pan_accum[0] += dx
        self._pan_accum[1] += dy
        if not self._input_timer.isActive():
            self._input_timer.start()

    # ------------------------------------------------------------------- IK
    def _on_ik_mode_toggled(self, checked):
        self.viewport.ik_mode = bool(checked)
        if checked:
            self._set_status("IK mode: drag a joint in the viewport")
        else:
            self._set_status("Orbit mode")
            self._ik_chain = None

    def _on_ik_depth_changed(self, value):
        self._ik_depth = float(value)

    @staticmethod
    def _ik_label(chain):
        table = {
            "arm_l": ("left hand", "left elbow"),
            "arm_r": ("right hand", "right elbow"),
            "leg_l": ("left foot", "left knee"),
            "leg_r": ("right foot", "right knee"),
            "spine": ("chest", "lower back"),
            "head": ("head", "neck"),
        }
        if chain in table:
            return table[chain]
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for side, side_name in (("l", "left"), ("r", "right")):
                if chain == f"{finger}_{side}":
                    return (f"{side_name} {finger} tip", f"{side_name} {finger} knuckle")
        return (chain, chain)

    def _on_ik_press(self, u, v):
        if self.client is None or not self.client.is_ready:
            return
        self._ik_chain = None
        self._ik_joint = "tip"
        self._ik_press_ndc = (u, v)
        self.client.send({"type": "pick_ik", "u": u, "v": v})
        self._set_status("Looking for a joint under the cursor…")

    def _on_ik_pick(self, pick):
        chain = pick.get("chain") if isinstance(pick, dict) else None
        if not chain:
            self._ik_chain = None
            self._set_status("Nothing to grab — press closer to a hand, foot or head.", error=True)
            return
        self._ik_chain = chain
        self._ik_joint = (pick.get("joint") or "tip") if isinstance(pick, dict) else "tip"
        tip_label, mid_label = self._ik_label(chain)
        if self._ik_press_ndc is not None:
            self._on_ik_drag(*self._ik_press_ndc)
        if self._ik_joint == "mid":
            self._set_status(f"Steering the {mid_label} — drag around to change its direction")
        else:
            self._set_status(f"Moving the {tip_label}")

    def _on_ik_drag(self, u, v):
        if self.client is None or not self.client.is_ready or not self._ik_chain:
            return
        if self._ik_joint == "mid":
            header = {"type": "set_ik_pole", "chain": self._ik_chain, "u": u, "v": v}
        else:
            header = {"type": "set_ik_screen", "chain": self._ik_chain, "u": u, "v": v,
                      "depth": self._ik_depth}
            pole = self._ik_poles.get(self._ik_chain)
            if pole:
                header["pole"] = pole
        self.client.send(header)
        self._schedule_preview()

    def _on_ik_release(self):
        if self._ik_chain and self._ik_joint != "mid":
            self._request_canvas()
        self._ik_chain = None
        self._ik_press_ndc = None

    def _on_ik_result(self, result):
        if not isinstance(result, dict):
            return
        if isinstance(result.get("pole"), list) and result.get("chain"):
            self._ik_poles[result["chain"]] = [float(v) for v in result["pole"]]
        error = result.get("error")
        if result.get("clamped"):
            self._set_status("IK: target out of reach — limb fully stretched")
        elif isinstance(error, (int, float)) and error > 0.01:
            self._set_status(f"IK: reached within {error * 100:.0f} cm")

    def _on_zoom(self, factor):
        if self.client is None or not self.client.is_ready:
            return
        self.client.send({"type": "zoom", "factor": factor})
        self._schedule_preview()

    def _flush_input(self):
        if self.client is None or not self.client.is_ready:
            return
        if self._orbit_accum[0] or self._orbit_accum[1]:
            dyaw = -self._orbit_accum[0] * 0.4
            dpitch = self._orbit_accum[1] * 0.3
            self._orbit_accum = [0.0, 0.0]
            self.client.send({"type": "orbit", "dyaw": dyaw, "dpitch": dpitch})
            self._schedule_preview()
        if self._pan_accum[0] or self._pan_accum[1]:
            dx, dy = self._pan_accum
            self._pan_accum = [0.0, 0.0]
            self.client.send({"type": "pan", "dx": dx, "dy": dy})
            self._schedule_preview()

    # -------------------------------------------------------------- responses
    def _on_frame(self, payload, header):
        width, height = int(header.get("width", 0)), int(header.get("height", 0))
        if not width or not height:
            return
        image = QtGui.QImage(payload, width, height, width * 4, canvas_mod._FMT_RGBA8888).copy()
        if image.isNull():
            self._set_status("Received a corrupt frame from the helper", error=True)
            return
        preview = bool(header.get("preview", True))
        if preview:
            self._preview_frames += 1
            pixmap = QtGui.QPixmap.fromImage(image)
            self.viewport.setPixmap(pixmap.scaled(
                self.viewport.size(),
                Qt.AspectRatioMode.KeepAspectRatio if QT6 else Qt.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation if QT6 else Qt.SmoothTransformation,
            ))
            ms = header.get("render_ms")
            if ms is not None:
                self._set_status(f"Ready · preview {ms:.1f} ms")
            return

        self._last_frame = (payload, width, height)
        if not self._frame_pending_canvas:
            return
        self._frame_pending_canvas = False
        self._write_to_canvas(payload, width, height)

    def _write_to_canvas(self, payload, width, height):
        document = Krita.instance().activeDocument()
        if document is None:
            self._set_status("No document open — open or create one first.", error=True)
            return
        try:
            node, created = canvas_mod.ensure_layer(document, self._layer_name)
            result = canvas_mod.write_frame(document, node, payload, width, height,
                                            premultiplied=canvas_mod.KRITA_PREMULTIPLIED)
        except canvas_mod.CanvasError as exc:
            self._set_status(f"Canvas update failed: {exc}", error=True)
            return
        except Exception as exc:  # Krita API surprises must not kill the docker
            self._set_status(f"Canvas update failed: {exc}", error=True)
            return
        doc_w, doc_h = document.width(), document.height()
        note = " (cropped to canvas)" if result["cropped"] else ""
        self._set_status(
            f"{'Created' if created else 'Updated'} layer “{self._layer_name}” "
            f"{result['written'][0]}×{result['written'][1]} on a {doc_w}×{doc_h} canvas{note}"
        )
        self._selftest_results["canvas_write"] = result

    def _apply_pose_from_helper(self, pose: dict):
        if not isinstance(pose, dict):
            return
        self._pose = pose
        self._refresh_rotation_rows()

    def _merge_pose_from_helper(self, partial: dict):
        if not isinstance(partial, dict):
            return
        for name, spec in partial.items():
            self._pose[name] = spec
        self._refresh_rotation_rows()

    def _on_joint_updated(self, name, rotation):
        self._pose.setdefault(name, {})["rotation"] = rotation
        if name == self._current_joint:
            self._refresh_rotation_rows()

    def _on_camera_changed(self, camera):
        self._camera = camera
        self._sync_camera_ui()

    def _on_light_changed(self, light):
        self._light = light
        self._sync_light_ui()

    def _on_model_changed(self, transform):
        self._model = transform
        self._sync_model_ui()

    def _on_proportions_changed(self, proportions):
        if not isinstance(proportions, dict):
            return
        self._proportions = proportions
        self._sync_proportions_ui()

    # ------------------------------------------------------------- UI syncing
    def _sync_camera_ui(self):
        self._updating = True
        try:
            mapping = {"yaw": "yaw_deg", "pitch": "pitch_deg", "distance": "distance",
                       "fov": "fov_deg", "roll": "roll_deg", "height": "height"}
            for key, field in mapping.items():
                if field in self._camera and key in self.cam_rows:
                    self.cam_rows[key].set_value(float(self._camera[field]))
        finally:
            self._updating = False

    def _sync_light_ui(self):
        self._updating = True
        try:
            mapping = {"azimuth": "azimuth_deg", "elevation": "elevation_deg",
                       "intensity": "intensity", "ambient": "ambient"}
            for key, field in mapping.items():
                if field in self._light and key in self.light_rows:
                    self.light_rows[key].set_value(float(self._light[field]))
        finally:
            self._updating = False

    def _sync_model_ui(self):
        self._updating = True
        try:
            for axis, value in zip(("X", "Y", "Z"), self._model.get("rotation_deg", [0, 0, 0])):
                self.model_rot_rows[axis].set_value(float(value))
            for axis, value in zip(("X", "Y", "Z"), self._model.get("offset", [0, 0, 0])):
                self.model_offset_rows[axis].set_value(float(value))
            self.scale_row.set_value(float(self._model.get("scale", 1.0)))
        finally:
            self._updating = False

    def _sync_proportions_ui(self):
        self._updating = True
        try:
            for key, row in self.proportion_rows.items():
                bounds = self._proportion_bounds.get(key)
                if bounds:
                    row.set_range(float(bounds.get("min", 0.5)), float(bounds.get("max", 2.0)))
                row.set_value(float(self._proportions.get(key, 1.0)))
        finally:
            self._updating = False

    # ----------------------------------------------------------------- actions
    def _reset_camera(self):
        defaults = self._settings.get("camera", {})
        self._camera = dict(defaults)
        if self.client is not None and self.client.is_ready:
            self.client.send({"type": "set_camera", "camera": defaults})
        self._sync_camera_ui()
        self._schedule_preview()

    def _reset_model(self):
        defaults = self._settings.get("model_transform", {})
        self._model = dict(defaults)
        if self.client is not None and self.client.is_ready:
            self.client.send({"type": "set_model", "model_transform": defaults})
        self._sync_model_ui()
        self._schedule_preview()

    def _apply_finger_preset(self, name):
        if self.client is None or not self.client.is_ready:
            return
        self.client.send({"type": "finger_preset", "name": name})
        self._schedule_preview()
        self._request_canvas()

    def _mirror(self, side):
        if self.client is None or not self.client.is_ready:
            return
        self.client.send({"type": "mirror", "from_side": side})
        self._schedule_preview()
        self._request_canvas()

    def _reset_pose(self):
        if self.client is None or not self.client.is_ready:
            return
        self.client.send({"type": "reset"})
        self._schedule_preview()

    def _save_pose(self):
        if self.client is None or not self.client.is_ready:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save pose", str(Path.home() / "pose.json"), "Pose JSON (*.json)"
        )
        if path:
            self.client.send({"type": "save_pose", "path": path})
            self._set_status(f"Pose saved to {path}")

    def _load_pose(self):
        if self.client is None or not self.client.is_ready:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load pose", str(Path.home()), "Pose JSON (*.json)"
        )
        if path:
            self.client.send({"type": "load_pose", "path": path})
            self._set_status(f"Loaded pose {path}")
            self._request_canvas()

    def _pick_light_colour(self):
        colour = self._light.get("color", [1.0, 1.0, 1.0])
        initial = QtGui.QColor.fromRgbF(*colour)
        chosen = QtWidgets.QColorDialog.getColor(initial, self, "Light colour")
        if not chosen.isValid():
            return
        rgb = [chosen.redF(), chosen.greenF(), chosen.blueF()]
        self._light["color"] = rgb
        if self.client is not None and self.client.is_ready:
            self.client.send({"type": "set_light", "light": {"color": rgb}})
        self._schedule_preview()
        self._request_canvas()

    def _pick_model_colour(self):
        colour = self._light.get("object_color", [0.72, 0.72, 0.75])
        initial = QtGui.QColor.fromRgbF(*colour)
        chosen = QtWidgets.QColorDialog.getColor(initial, self, "Model colour")
        if not chosen.isValid():
            return
        rgb = [chosen.redF(), chosen.greenF(), chosen.blueF()]
        self._light["object_color"] = rgb
        if self.client is not None and self.client.is_ready:
            self.client.send({"type": "set_light", "light": {"object_color": rgb}})
        self._schedule_preview()
        self._request_canvas()

    def _use_canvas_size(self):
        document = Krita.instance().activeDocument()
        if document is None:
            self._set_status("No document open.", error=True)
            return
        self.width_spin.setValue(min(document.width(), 4096))
        self.height_spin.setValue(min(document.height(), 4096))

    def _on_layer_name_changed(self):
        name = self.layer_name_edit.text().strip()
        if name:
            self._layer_name = name

    def _clear_layer(self):
        document = Krita.instance().activeDocument()
        if document is None:
            self._set_status("No document open.", error=True)
            return
        node = canvas_mod.find_layer(document, self._layer_name)
        if node is None:
            self._set_status(f"No layer named “{self._layer_name}” yet.", error=True)
            return
        canvas_mod.clear_layer(document, node)
        self._set_status(f"Cleared layer “{self._layer_name}”")

    def _new_document(self):
        instance = Krita.instance()
        width, height = 1000, 1400
        try:
            # signature (Krita 6 stubs): w, h, name, colorModel, colorDepth, profile, resolution
            doc = instance.createDocument(width, height, "Mannequin pose", "RGBA", "U8", "", 72.0)
            if doc is None:
                self._set_status("Krita refused to create the document", error=True)
                return
            instance.activeWindow().addView(doc)
            self._set_status("Created a 1000×1400 RGBA document")
        except Exception as exc:
            self._set_status(f"Could not create a document: {exc}", error=True)

    # --------------------------------------------------------------- selftest
    def _run_selftest(self):
        """Unattended end-to-end check used by tools/spikes/s34_krita_selftest.sh."""
        try:
            self._selftest_results["ready"] = True
            self.tabs.setCurrentIndex(0)
            self._apply_finger_preset("fist")
            self.client.send({"type": "set_pose", "joints": {
                "upperarm_l": [0, 0, -55], "forearm_l": [0, 0, 90],
                "thigh_r": [40, 0, 0], "calf_r": [-70, 0, 0],
            }})
            self.request_preview()
            document = Krita.instance().activeDocument()
            if document is None:
                self._new_document()
                document = Krita.instance().activeDocument()
            self._selftest_results["document"] = (
                (document.width(), document.height()) if document is not None else None
            )
            # known frame -> layer, then read back
            # 1. known frame -> layer -> read back, to settle channel order + alpha
            payload = self._selftest_frame(64, 32)
            node, created = canvas_mod.ensure_layer(document, "Poseify Selftest")
            result = canvas_mod.write_frame(document, node, payload, 64, 32, premultiplied=True)
            readback = bytes(node.pixelData(0, 0, 64, 32))
            self._selftest_results["layer_write"] = result
            self._selftest_results["readback_len"] = len(readback)
            self._selftest_results["quadrants_bgra"] = {
                "red_opaque": list(readback[(8 * 64 + 8) * 4:(8 * 64 + 8) * 4 + 4]),
                "green_opaque": list(readback[(8 * 64 + 56) * 4:(8 * 64 + 56) * 4 + 4]),
                "blue_half": list(readback[(24 * 64 + 8) * 4:(24 * 64 + 8) * 4 + 4]),
                "transparent": list(readback[(24 * 64 + 56) * 4:(24 * 64 + 56) * 4 + 4]),
            }
            # 2. full frame through the real helper, onto the mannequin layer
            self._frame_pending_canvas = True
            self.client.request_final(256, 256, "shaded")
            self._selftest_results["requested_final"] = True
            QtCore.QTimer.singleShot(2500, self._selftest_check_mannequin)
        except Exception as exc:
            import traceback
            self._selftest_results["error"] = f"{exc}\n{traceback.format_exc()}"
            self._finish_selftest()

    def _selftest_check_mannequin(self):
        """Confirm the real render landed on the mannequin layer."""
        try:
            document = Krita.instance().activeDocument()
            node = canvas_mod.find_layer(document, self._layer_name)
            self._selftest_results["mannequin_layer_found"] = node is not None
            if node is not None:
                px = bytes(node.pixelData(0, 0, 256, 256))
                self._selftest_results["mannequin_layer_bytes"] = len(px)
                self._selftest_results["mannequin_nonzero_alpha"] = sum(1 for i in range(3, len(px), 4) if px[i])
                # a sample of the alpha channel histogram
                alphas = sorted(set(px[3::4]))
                self._selftest_results["alpha_values_seen"] = len(alphas)
            # 3. a second final render must update the SAME layer, not create another
            before = len([n for n in document.rootNode().childNodes() if n.name() == self._layer_name])
            self._frame_pending_canvas = True
            self.client.request_final(200, 200, "silhouette")
            QtCore.QTimer.singleShot(2500, lambda: self._selftest_second(before, document))
        except Exception as exc:
            import traceback
            self._selftest_results["error"] = f"{exc}\n{traceback.format_exc()}"
            self._finish_selftest()

    def _selftest_second(self, before, document):
        try:
            after = len([n for n in document.rootNode().childNodes() if n.name() == self._layer_name])
            self._selftest_results["layer_count_before"] = before
            self._selftest_results["layer_count_after"] = after
            self._selftest_results["preview_frames"] = self._preview_frames
            self._selftest_results["viewport_has_pixmap"] = self.viewport.pixmap() is not None
            node = canvas_mod.find_layer(document, self._layer_name)
            if node is not None:
                px = bytes(node.pixelData(0, 0, 200, 200))
                self._selftest_results["silhouette_nonzero_alpha"] = sum(1 for i in range(3, len(px), 4) if px[i])
            # undo history must not be flooded by re-renders
            undo = Krita.instance().action("edit_undo")
            if undo is not None:
                self._selftest_results["undo_action_text"] = undo.text()
                self._selftest_results["undo_action_enabled"] = undo.isEnabled()
            self._selftest_latency()
        except Exception as exc:
            import traceback
            self._selftest_results["error"] = f"{exc}\n{traceback.format_exc()}"
            self._finish_selftest()

    def _selftest_latency(self):
        """Measure drag -> visible frame inside the real docker (S4)."""
        try:
            import statistics

            samples = []
            for _ in range(15):
                loop = QtCore.QEventLoop()
                state = {}

                def on_frame(_payload, header, loop=loop, state=state):
                    if header.get("preview", True):
                        state["t"] = time.perf_counter()
                        loop.quit()

                self.client.frame_ready.connect(on_frame)
                t0 = time.perf_counter()
                self.client.send({"type": "orbit", "dyaw": 2.0, "dpitch": 0.5})
                self.client.request_preview({"mode": self.mode_combo.currentText()})
                QtCore.QTimer.singleShot(3000, loop.quit)
                loop.exec()
                self.client.frame_ready.disconnect(on_frame)
                if "t" in state:
                    samples.append((state["t"] - t0) * 1000)
            if samples:
                samples.sort()
                self._selftest_results["latency_ms"] = {
                    "n": len(samples),
                    "min": round(samples[0], 2),
                    "median": round(statistics.median(samples), 2),
                    "p95": round(samples[min(len(samples) - 1, int(len(samples) * 0.95))], 2),
                    "max": round(samples[-1], 2),
                }
        except Exception as exc:
            self._selftest_results["latency_error"] = str(exc)
        self._selftest_proportions()

    def _selftest_proportions(self):
        """Prove the proportion sliders change the render and keep the feet planted."""
        try:
            def silhouette(height_factor):
                self.client.send({"type": "set_proportions",
                                  "proportions": {"height": height_factor}})
                loop = QtCore.QEventLoop()
                state = {}

                def on_frame(payload, header, loop=loop, state=state):
                    if not header.get("preview", True):
                        state.update(payload=payload, w=header.get("width"), h=header.get("height"))
                        loop.quit()

                self.client.frame_ready.connect(on_frame)
                self.client.request_final(600, 900, "silhouette")
                QtCore.QTimer.singleShot(5000, loop.quit)
                loop.exec()
                self.client.frame_ready.disconnect(on_frame)
                px, w, h = state["payload"], state["w"], state["h"]
                rows = [y for y in range(h) if any(px[(y * w + x) * 4 + 3] for x in range(0, w, 3))]
                return rows[0], rows[-1], h

            # Zoom out first, otherwise the taller figure is clipped by the frame and
            # the measured ratio saturates (observed: 1.105x instead of 1.25x).
            distance = float(self._camera.get("distance", 3.2))
            self.client.send({"type": "set_camera", "camera": {"distance": distance * 1.7}})
            base_lo, base_hi, image_h = silhouette(1.0)
            tall_lo, tall_hi, _ = silhouette(1.25)
            self.client.send({"type": "set_camera", "camera": {"distance": distance}})
            base_px = max(1, base_hi - base_lo)
            self._selftest_results["proportions"] = {
                "base_px": base_hi - base_lo,
                "height_1_25_px": tall_hi - tall_lo,
                "height_ratio": round((tall_hi - tall_lo) / base_px, 3),
                "head_shift_px": tall_lo - base_lo,
                "feet_shift_px": tall_hi - base_hi,
                "image_h": image_h,
            }
            self.client.send({"type": "set_proportions", "proportions": {"height": 1.0}})
        except Exception as exc:
            self._selftest_results["proportions_error"] = str(exc)
        self._selftest_ik()

    def _selftest_ik(self):
        """Exercise IK end to end: world target, picking and screen-space drag."""
        try:
            def request(header, signal_name, timeout=5000):
                loop = QtCore.QEventLoop()
                state = {}
                signal = getattr(self.client, signal_name)

                def on_payload(payload, loop=loop, state=state):
                    state["payload"] = payload
                    loop.quit()

                signal.connect(on_payload)
                self.client.send(header)
                QtCore.QTimer.singleShot(timeout, loop.quit)
                loop.exec()
                signal.disconnect(on_payload)
                return state.get("payload") or {}

            record = {}
            entry = (self._ik_anchors or {}).get("arm_l") or {}
            tip = entry.get("tip")
            root = entry.get("root")
            record["anchor"] = tip
            if tip and root:
                # inside the arm's reach: 72% of the way out from the shoulder
                target = [root[i] + (tip[i] - root[i]) * 0.72 for i in range(3)]
                target[1] += 0.06
                world = request({"type": "set_ik", "chain": "arm_l", "target": target},
                                "ik_result")
                record["world_error_m"] = world.get("error")
                record["clamped"] = world.get("clamped")
                record["rotation_count"] = len(world.get("rotations") or {})
                wrist = world.get("wrist")
                ndc = world.get("wrist_ndc")
                if ndc:
                    pick = request({"type": "pick_ik", "u": ndc[0], "v": ndc[1]}, "ik_pick")
                    record["pick_chain"] = pick.get("chain")
                    record["pick_distance"] = pick.get("distance")
                    # drag inward/up, away from full extension
                    screen = request({"type": "set_ik_screen", "chain": "arm_l",
                                      "u": ndc[0] - 0.08, "v": ndc[1] + 0.05}, "ik_result")
                    record["screen_error_m"] = screen.get("error")
                    record["screen_clamped"] = screen.get("clamped")
                    moved = screen.get("wrist")
                    if wrist and moved:
                        record["wrist_change_m"] = round(float(sum(
                            (moved[i] - wrist[i]) ** 2 for i in range(3)) ** 0.5), 4)
                    elbow = screen.get("mid")
                    elbow_ndc = screen.get("mid_ndc")
                    if elbow and elbow_ndc:
                        steered = request({"type": "set_ik_pole", "chain": "arm_l",
                                           "u": elbow_ndc[0] + 0.12,
                                           "v": elbow_ndc[1] + 0.12}, "ik_result")
                        record["steer_error_m"] = steered.get("error")
                        moved_elbow = steered.get("mid")
                        if moved_elbow:
                            record["elbow_change_m"] = round(float(sum(
                                (moved_elbow[i] - elbow[i]) ** 2 for i in range(3)) ** 0.5), 4)
            head = (self._ik_anchors or {}).get("head") or {}
            if head.get("tip") and head.get("root"):
                htip, hroot = head["tip"], head["root"]
                htarget = [hroot[i] + (htip[i] - hroot[i]) * 0.6 for i in range(3)]
                hres = request({"type": "set_ik", "chain": "head", "target": htarget},
                               "ik_result")
                record["head_error_m"] = hres.get("error")
                record["head_clamped"] = hres.get("clamped")
            # prove the IK pose actually reaches the canvas
            loop = QtCore.QEventLoop()
            state = {}

            def on_frame(payload, header, loop=loop, state=state):
                if not header.get("preview", True):
                    state["alpha"] = sum(1 for i in range(3, len(payload), 4) if payload[i])
                    loop.quit()

            self.client.frame_ready.connect(on_frame)
            self.client.request_final(600, 900, "silhouette")
            QtCore.QTimer.singleShot(5000, loop.quit)
            loop.exec()
            self.client.frame_ready.disconnect(on_frame)
            record["silhouette_px"] = state.get("alpha")
            self._selftest_results["ik"] = record
        except Exception as exc:
            self._selftest_results["ik_error"] = str(exc)
        self._finish_selftest()

    @staticmethod
    def _selftest_frame(width, height):
        """4 quadrants: opaque red, opaque green, 50% blue, transparent."""
        rows = []
        for y in range(height):
            row = bytearray()
            for x in range(width):
                if x < width // 2 and y < height // 2:
                    row += bytes((255, 0, 0, 255))
                elif x >= width // 2 and y < height // 2:
                    row += bytes((0, 255, 0, 255))
                elif x < width // 2:
                    row += bytes((0, 0, 255, 128))
                else:
                    row += bytes((0, 0, 0, 0))
            rows.append(bytes(row))
        return b"".join(rows)

    def _finish_selftest(self):
        out = self.root / "build" / "krita_selftest.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        self._selftest_results["pose"] = {
            "head": self._pose.get("head", {}).get("rotation"),
        }
        out.write_text(json.dumps(self._selftest_results, indent=2))
        _log(f"selftest written to {out}")
        # dump the merged document through the raw pixel API (no export filters)
        try:
            document = Krita.instance().activeDocument()
            if document is not None:
                data = bytes(document.pixelData(0, 0, min(document.width(), 400), min(document.height(), 560)))
                (self.root / "build" / "krita_projection_bgra.raw").write_bytes(data)
                self._selftest_results["projection_bytes"] = len(data)
                out.write_text(json.dumps(self._selftest_results, indent=2))
        except Exception as exc:
            _log(f"selftest projection dump failed: {exc}")
        QtCore.QTimer.singleShot(300, self._quit_krita)

    def _quit_krita(self):
        if self.client is not None:
            self.client.stop()
        for document in Krita.instance().documents():
            try:
                document.setModified(False)
            except Exception:
                pass
        try:
            Krita.instance().action("file_quit").trigger()
        except Exception as exc:
            _log(f"could not quit Krita: {exc}")

    # --------------------------------------------------------------- Krita API
    def canvasChanged(self, canvas):
        """Called by Krita when the active canvas changes."""
        pass


def _b64(data) -> str:
    import base64

    if data is None:
        return ""
    if isinstance(data, memoryview):
        data = data.tobytes()
    return base64.b64encode(bytes(data)).decode("ascii")
