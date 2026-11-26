"""Socket client + helper process management for the Krita docker.

Rules this file follows:
* Only the standard library plus the PyQt that Krita already ships. No numpy,
  no pillow, nothing from the helper package.
* Every blocking socket operation happens on a QThread, never on the main
  thread, so the Krita UI cannot freeze.
* Frames are coalesced: at most one render is in flight; the newest state wins.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path

# Krita 6 ships Qt6/PyQt6, Krita 5 ships PyQt5. Support both.
try:  # pragma: no cover - depends on the host application
    from PyQt6 import QtCore
    from PyQt6.QtCore import pyqtSignal as Signal, pyqtSlot as Slot

    QT_MAJOR = 6
except ImportError:  # pragma: no cover
    from PyQt5 import QtCore
    from PyQt5.QtCore import pyqtSignal as Signal, pyqtSlot as Slot

    QT_MAJOR = 5

PROTOCOL_VERSION = 1
CLIENT_VERSION = "1.0.0"
MAX_HEADER = 1 << 20
MAX_PAYLOAD = 512 * 1024 * 1024


class ProtocolError(Exception):
    pass


def pack_message(header: dict, payload: bytes = b"") -> bytes:
    if payload:
        header = {**header, "payload_len": len(payload)}
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(raw)) + raw + payload


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    while n > 0:
        chunk = sock.recv(n)
        if not chunk:
            raise EOFError("helper closed the connection")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket):
    (header_len,) = struct.unpack(">I", recv_exact(sock, 4))
    if header_len == 0 or header_len > MAX_HEADER:
        raise ProtocolError(f"bad header length {header_len}")
    header = json.loads(recv_exact(sock, header_len).decode("utf-8"))
    payload_len = int(header.get("payload_len", 0))
    if payload_len < 0 or payload_len > MAX_PAYLOAD:
        raise ProtocolError(f"bad payload length {payload_len}")
    payload = recv_exact(sock, payload_len) if payload_len else b""
    return header, payload


def default_socket_path() -> str:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime) if runtime and Path(runtime).is_dir() else Path(tempfile.gettempdir())
    return str(base / f"poseify-{os.getuid()}.sock")


def find_project_root() -> Path | None:
    """Locate the checkout that holds config/settings.json.

    Works whether the plugin was symlinked or copied into pykrita (install.sh
    writes project_root.txt in the copy case).
    """
    env = os.environ.get("POSEIFY_ROOT")
    if env and (Path(env) / "config" / "settings.json").is_file():
        return Path(env)
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:6]:
        if (parent / "config" / "settings.json").is_file():
            return parent
    marker = here.parent / "project_root.txt"
    if marker.is_file():
        candidate = Path(marker.read_text().strip())
        if (candidate / "config" / "settings.json").is_file():
            return candidate
    return None


class _Reader(QtCore.QThread):
    message = Signal(object, object)     # header dict, payload bytes
    failed = Signal(str)

    def __init__(self, sock: socket.socket, parent=None):
        super().__init__(parent)
        self._sock = sock
        self._stop = threading.Event()

    def run(self):
        try:
            while not self._stop.is_set():
                header, payload = recv_message(self._sock)
                self.message.emit(header, payload)
        except EOFError:
            if not self._stop.is_set():
                self.failed.emit("helper disconnected")
        except OSError as exc:
            if not self._stop.is_set():
                self.failed.emit(f"helper connection error: {exc}")
        except Exception as exc:  # malformed frame etc.
            if not self._stop.is_set():
                self.failed.emit(f"protocol error: {exc}")

    def stop(self):
        self._stop.set()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        self.wait(2000)


class HelperClient(QtCore.QObject):
    """Owns QProcess + socket. All public methods are main-thread safe."""

    status_changed = Signal(str)          # human readable status
    ready = Signal(dict)                  # hello payload: joints, limits, presets...
    frame_ready = Signal(bytes, dict)     # RGBA bytes, header
    failed = Signal(str)                  # readable error for the UI
    pose_replaced = Signal(dict)          # full pose after mirror/reset/load
    joints_changed = Signal(dict)         # partial pose (finger preset)
    joint_updated = Signal(str, list)     # one joint after clamping
    camera_changed = Signal(dict)
    light_changed = Signal(dict)
    model_changed = Signal(dict)
    proportions_changed = Signal(dict)
    ik_result = Signal(dict)              # after set_ik / set_ik_screen
    ik_pick = Signal(dict)                # after pick_ik: {chain, distance}

    def __init__(self, project_root: Path, parent=None):
        super().__init__(parent)
        self.project_root = Path(project_root)
        self.socket_path = default_socket_path()
        self._proc: QtCore.QProcess | None = None
        self._sock: socket.socket | None = None
        self._reader: _Reader | None = None
        self._send_lock = threading.Lock()
        self._preview_inflight = False
        self._preview_pending = False
        self._final_inflight = False
        self._gen = 0
        self._stopping = False
        self._ready = False
        self.helper_log = self.project_root / "build" / "helper.log"
        self.helper_log.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ state
    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def is_running(self) -> bool:
        return self._proc is not None

    def helper_python(self) -> Path:
        if os.name == "nt":
            return self.project_root / ".venv-helper" / "Scripts" / "python.exe"
        return self.project_root / ".venv-helper" / "bin" / "python"

    # ---------------------------------------------------------------- process
    def start(self):
        if self._proc is not None:
            return
        python = self.helper_python()
        if not python.is_file():
            self.failed.emit(
                f"Helper virtual environment not found at {python}. "
                "Run ./setup.sh in the project folder first."
            )
            return
        self._stopping = False
        self._ready = False
        self.status_changed.emit("Starting 3D helper…")

        # remove a stale socket so bind() cannot fail on a leftover from a crash
        try:
            Path(self.socket_path).unlink(missing_ok=True)
        except OSError as exc:
            self.failed.emit(f"Cannot clear stale socket {self.socket_path}: {exc}")
            return

        env = QtCore.QProcessEnvironment.systemEnvironment()
        # Critical on Wayland/X11 machines (verified): with DISPLAY set, libGLX
        # aborts the helper process with an X error before EGL is even tried.
        for var in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM", "QT_PLUGIN_PATH"):
            env.remove(var)
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONDONTWRITEBYTECODE", "1")

        proc = QtCore.QProcess(self)
        proc.setProgram(str(python))
        proc.setArguments([
            "-m", "helper.server",
            "--socket", self.socket_path,
            "--root", str(self.project_root),
            "--log", str(self.helper_log),
            "--idle-timeout", "900",
        ])
        proc.setWorkingDirectory(str(self.project_root))
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_process_error)
        proc.readyReadStandardOutput.connect(self._on_helper_output)
        self._proc = proc
        proc.start()
        if not proc.waitForStarted(5000):
            self.failed.emit(f"Could not start the helper process: {proc.errorString()}")
            self._proc = None
            return
        self._connect_socket(deadline=time.time() + 15.0)

    def _on_helper_output(self):
        if self._proc is None:
            return
        data = bytes(self._proc.readAllStandardOutput())
        if data:
            text = data.decode("utf-8", "replace").strip()
            if text:
                print("[poseify helper]", text)

    def _on_process_error(self, error):
        self.failed.emit(f"Helper process error: {error}")

    def _on_finished(self, code, status):
        was_ready = self._ready
        self._ready = False
        self._teardown_socket()
        self._proc = None
        if self._stopping:
            self.status_changed.emit("3D helper stopped")
            return
        message = (
            f"The 3D helper exited unexpectedly (code {code}). "
            f"See {self.helper_log}."
        )
        if was_ready:
            self.failed.emit(message)
        else:
            self.failed.emit(message + " It may have failed to start.")

    def _connect_socket(self, deadline: float):
        last_error = None
        while time.time() < deadline:
            if self._proc is None:
                return
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(2.0)
                sock.connect(self.socket_path)
                sock.settimeout(None)
                self._sock = sock
                break
            except OSError as exc:
                last_error = exc
                time.sleep(0.15)
        if self._sock is None:
            self.failed.emit(
                f"Helper started but did not answer on {self.socket_path}: {last_error}. "
                f"Check {self.helper_log}."
            )
            self.stop()
            return

        # handshake synchronously, BEFORE the reader thread starts, so the
        # hello reply cannot be consumed by the reader
        reply = self.request({
            "type": "hello",
            "protocol": PROTOCOL_VERSION,
            "client_version": CLIENT_VERSION,
            "platform": f"krita-pyqt{QT_MAJOR}",
            "pid": os.getpid(),
        })
        if reply is None:
            self.failed.emit("Helper did not answer the handshake.")
            self.stop()
            return
        if reply.get("type") == "error":
            self.failed.emit(reply.get("message", "handshake rejected"))
            self.stop()
            return
        if reply.get("protocol") != PROTOCOL_VERSION:
            self.failed.emit(
                f"Protocol mismatch: docker v{PROTOCOL_VERSION}, helper "
                f"v{reply.get('protocol')}. Reinstall both from the same checkout."
            )
            self.stop()
            return
        self._reader = _Reader(self._sock, self)
        self._reader.message.connect(self._on_message)
        self._reader.failed.connect(self._on_reader_failed)
        self._reader.start()

        self._ready = True
        renderer = reply.get("renderer", {})
        note = " (software rendering)" if reply.get("software_rendering") else ""
        self.status_changed.emit(f"3D helper ready — {renderer.get('renderer', '?')}{note}")
        self.ready.emit(reply)

    def stop(self, timeout_ms: int = 3000):
        self._stopping = True
        self._ready = False
        if self._sock is not None:
            try:
                with self._send_lock:
                    self._sock.sendall(pack_message({"type": "shutdown"}))
            except OSError:
                pass
        self._teardown_socket()
        if self._proc is not None:
            proc = self._proc
            if not proc.waitForFinished(timeout_ms):
                proc.kill()
                proc.waitForFinished(1000)
            self._proc = None
        self.status_changed.emit("3D helper stopped")

    def restart(self):
        self.stop()
        self.start()

    def _teardown_socket(self):
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    # --------------------------------------------------------------- requests
    def _send(self, header: dict) -> bool:
        if self._sock is None:
            return False
        try:
            with self._send_lock:
                self._sock.sendall(pack_message(header))
            return True
        except OSError as exc:
            self.failed.emit(f"Lost connection to the 3D helper: {exc}")
            return False

    def request(self, header: dict, timeout: float = 10.0):
        """Synchronous request used only during the handshake (before the reader runs)."""
        if self._sock is None:
            return None
        try:
            self._sock.sendall(pack_message(header))
            self._sock.settimeout(timeout)
            reply, _payload = recv_message(self._sock)
            self._sock.settimeout(None)
            if reply.get("type") == "frame":
                return reply
            return reply
        except (OSError, EOFError, ProtocolError) as exc:
            self.failed.emit(f"Handshake failed: {exc}")
            return None

    def send(self, header: dict):
        """Fire-and-forget command (the reply arrives on the reader thread)."""
        return self._send(header)

    # ------------------------------------------------------------ frame flow
    def request_preview(self, extra: dict | None = None):
        if not self._ready:
            return
        if self._preview_inflight:
            self._preview_pending = True
            return
        self._gen += 1
        header = {"type": "render_preview", "gen": self._gen}
        if extra:
            header.update(extra)
        if self._send(header):
            self._preview_inflight = True
        self._preview_pending = False

    def request_final(self, width: int, height: int, mode: str = "shaded", samples: int | None = None):
        header = {"type": "render_final", "width": int(width), "height": int(height), "mode": mode}
        if samples is not None:
            header["samples"] = int(samples)
        self._gen += 1
        header["gen"] = self._gen
        self._send(header)

    # ------------------------------------------------------------- dispatching
    @Slot(object, object)
    def _on_message(self, header, payload):
        kind = header.get("type")
        if kind == "frame":
            if header.get("preview", True):
                self._preview_inflight = False
            self.frame_ready.emit(payload, header)
            if self._preview_pending and self._ready:
                self._preview_pending = False
                self.request_preview()
            return
        if kind == "error":
            self.failed.emit(header.get("message", "helper error"))
            self._preview_inflight = False
            return
        if kind != "ok":
            return

        # targeted updates for UI synchronisation
        if isinstance(header.get("pose"), dict):
            self.pose_replaced.emit(header["pose"])
        if isinstance(header.get("joints"), dict):
            self.joints_changed.emit(header["joints"])
        if isinstance(header.get("name"), str) and "rotation" in header:
            self.joint_updated.emit(header["name"], list(header["rotation"]))
        if "camera" in header:
            self.camera_changed.emit(header["camera"])
        if "light" in header:
            self.light_changed.emit(header["light"])
        if "model_transform" in header:
            self.model_changed.emit(header["model_transform"])
        if isinstance(header.get("proportions"), dict):
            self.proportions_changed.emit(header["proportions"])
        if isinstance(header.get("ik"), dict):
            self.ik_result.emit(header["ik"])
        if isinstance(header.get("ik_pick"), dict):
            self.ik_pick.emit(header["ik_pick"])

    @Slot(str)
    def _on_reader_failed(self, message):
        self._ready = False
        self._preview_inflight = False
        self.failed.emit(message)
