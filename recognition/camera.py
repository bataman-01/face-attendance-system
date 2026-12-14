"""Threaded webcam reader (OpenCV). Always keeps only the newest frame -> no lag."""
import logging
import os
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


class CameraError(RuntimeError):
    pass


def _default_capture(index: int):
    if os.name == "nt":                       # DirectShow is far more reliable on Windows
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


class CameraService:
    def __init__(self, capture_factory: Optional[Callable[[int], object]] = None):
        self._factory = capture_factory or _default_capture
        self._cap = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self.last_error: Optional[str] = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self, index: int = 0, width: int = 640, height: int = 480):
        if self.running:
            return
        self.last_error = None
        try:
            cap = self._factory(index)
        except Exception as exc:
            raise CameraError(f"Could not access camera {index}: {exc}") from exc
        if cap is None or not cap.isOpened():
            raise CameraError(f"Could not open camera {index}. Is it connected and not used by "
                              "another application (Zoom, Teams, browser tab)?")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        deadline, frame = time.time() + 4, None          # make sure frames really arrive
        while time.time() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.05)
        else:
            cap.release()
            raise CameraError("Camera opened but returned no frames (permission blocked?).")
        self._cap, self._frame = cap, frame
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        log.info("Camera %s started", index)

    def _loop(self):
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > 40:
                    self.last_error = "Camera stopped delivering frames (unplugged?)."
                    log.error(self.last_error)
                    self._stop.set()
                    break
                time.sleep(0.05)
                continue
            failures = 0
            with self._lock:
                self._frame = frame
            time.sleep(0.005)
        self._release()

    def _release(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        self._release()
        self._thread = None
        with self._lock:
            self._frame = None
        log.info("Camera stopped")

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def jpeg(self, quality: int = 80) -> Optional[bytes]:
        frame = self.read()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None
