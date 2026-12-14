"""Real-time recognition loop: detect -> track -> embed -> match -> liveness -> mark attendance."""
import logging
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Deque, Dict, List, Optional

import cv2
import numpy as np

from recognition.camera import CameraError
from recognition.liveness import BlinkTracker, EyeDetector

log = logging.getLogger(__name__)

GREEN, AMBER, RED = (80, 175, 76), (0, 170, 255), (60, 60, 220)     # BGR


@dataclass
class Track:
    id: int
    box: tuple
    created: float
    last_seen: float
    user: Optional[dict] = None
    score: float = 0.0
    votes: Counter = field(default_factory=Counter)
    last_verified: float = 0.0
    last_embed: float = 0.0
    mismatches: int = 0
    unknown_hits: int = 0
    blink: BlinkTracker = field(default_factory=BlinkTracker)
    live: bool = False
    marked: bool = False
    next_try: float = 0.0
    status: str = "Detecting..."
    state: str = "pending"          # pending | unknown | known | marked


def _iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class RecognitionService:
    def __init__(self, camera, engine_provider: Callable, embeddings, attendance, settings,
                 eye_detector: Optional[EyeDetector] = None):
        self.camera, self.engine_provider = camera, engine_provider
        self.embeddings, self.attendance, self.settings = embeddings, attendance, settings
        self._eyes = eye_detector
        self._engine = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._events: Deque[dict] = deque(maxlen=100)
        self._event_seq = 0
        self._tracks: Dict[int, Track] = {}
        self._next_track = 1
        self._last_infer = 0.0
        self._notified: Dict[tuple, float] = {}
        self.fps = 0.0
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------ lifecycle
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def start(self):
        if self.running:
            return
        if not self.camera.running:
            raise CameraError("Camera is not running")
        self.prepare()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="recognition", daemon=True)
        self._thread.start()
        log.info("Recognition started")

    def prepare(self):
        """Load models and the embedding index (separate from start() so tests can drive step())."""
        self._engine = self.engine_provider()              # may raise EngineUnavailable
        if self._eyes is None and self.settings.snapshot().liveness_enabled:
            self._eyes = EyeDetector()                     # needs OpenCV's bundled Haar cascades
        self.embeddings.refresh()
        self._tracks.clear()
        self._last_infer = 0.0
        self.last_error = None

    def stop(self):
        self._stop.set()
        if self._thread and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)
        self._thread = None
        with self._lock:
            self._jpeg = None
        self._tracks.clear()
        log.info("Recognition stopped")

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    # ------------------------------------------------------------------ events
    def _event(self, kind: str, message: str, user: Optional[dict] = None, score: float = 0.0):
        with self._lock:
            self._event_seq += 1
            self._events.append({"id": self._event_seq, "time": datetime.now().strftime("%H:%M:%S"),
                                 "type": kind, "message": message,
                                 "name": user["full_name"] if user else "",
                                 "unique_id": user["unique_id"] if user else "",
                                 "score": round(score, 3)})

    def events_since(self, since: int = 0) -> List[dict]:
        with self._lock:
            return [e for e in self._events if e["id"] > since]

    def status(self) -> dict:
        cfg = self.settings.snapshot()
        act = self.attendance.active_session()
        return {"running": self.running, "camera": self.camera.running, "fps": round(self.fps, 1),
                "faces": len([t for t in self._tracks.values()]),
                "session": act["name"] if act else None, "threshold": cfg.recognition_threshold,
                "liveness": cfg.liveness_enabled, "error": self.last_error or self.camera.last_error}

    # ------------------------------------------------------------------ main loop
    def _run(self):
        last = time.time()
        while not self._stop.is_set():
            frame = self.camera.read()
            if frame is None:
                if not self.camera.running:
                    self.last_error = self.camera.last_error or "Camera stopped"
                    break
                time.sleep(0.02)
                continue
            try:
                self.step(frame)
                annotated = self.draw(frame)
                ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._lock:
                        self._jpeg = buf.tobytes()
            except Exception as exc:                        # never let the loop die silently
                log.exception("Recognition step failed")
                self.last_error = str(exc)
                time.sleep(0.5)
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - last, 1e-3))
            last = now
            time.sleep(0.01)
        self._stop.set()

    # ------------------------------------------------------------------ one iteration (testable)
    def step(self, frame: np.ndarray, now: Optional[float] = None) -> List[Track]:
        now = time.time() if now is None else now
        cfg = self.settings.snapshot()
        if now - self._last_infer >= cfg.infer_interval:
            self._infer(frame, now, cfg)
            self._last_infer = now
        self._liveness(frame, cfg)
        self._mark(now, cfg)
        for tid in [t.id for t in self._tracks.values() if now - t.last_seen > 1.5]:
            del self._tracks[tid]
        return list(self._tracks.values())

    def _infer(self, frame, now, cfg):
        faces = self._engine.detect(frame, cfg.detect_width, 0.90)
        faces = [f for f in faces if f.width >= cfg.min_face_px]

        # --- greedy IoU tracking: reuse identities instead of re-processing every frame
        pairs = sorted(((_iou(f.box, t.box), fi, tid) for fi, f in enumerate(faces)
                        for tid, t in self._tracks.items()), reverse=True)
        used_f, used_t, assigned = set(), set(), {}
        for score, fi, tid in pairs:
            if score < 0.25 or fi in used_f or tid in used_t:
                continue
            used_f.add(fi); used_t.add(tid); assigned[fi] = self._tracks[tid]
        for fi, f in enumerate(faces):
            if fi not in assigned:
                t = Track(self._next_track, f.box, now, now)
                self._next_track += 1
                self._tracks[t.id] = t
                assigned[fi] = t
            assigned[fi].box, assigned[fi].last_seen = f.box, now

        # --- embed only the faces that need (re)identification
        todo = [fi for fi in range(len(faces)) if self._needs_embedding(assigned[fi], now, cfg)]
        if todo:
            embs = self._engine.embed(frame, [faces[i] for i in todo])
            for fi, emb in zip(todo, embs):
                t = assigned[fi]
                t.last_embed = now
                self._apply_match(t, self.embeddings.match(emb, cfg.recognition_threshold,
                                                           cfg.recognition_margin), now, cfg)

    @staticmethod
    def _needs_embedding(t: Track, now: float, cfg) -> bool:
        if t.user is None:
            gap = 0.0 if t.unknown_hits < 5 else 1.0         # slow down on persistent strangers
            return now - t.last_embed >= gap
        return now - t.last_verified >= cfg.reverify_seconds

    def _apply_match(self, t: Track, m, now: float, cfg):
        if m.user is None:
            t.votes.clear()
            if t.user is not None:                            # reverification failed
                t.mismatches += 1
                if t.mismatches >= 2:
                    self._reset_identity(t)
            else:
                t.unknown_hits += 1
                t.state, t.status = "unknown", "Unknown"
            return
        t.score = m.score
        if t.user is not None:
            if t.user["id"] == m.user["id"]:
                t.last_verified, t.mismatches = now, 0
            else:
                t.mismatches += 1
                if t.mismatches >= 2:
                    self._reset_identity(t)
            return
        t.votes[m.user["id"]] += 1
        uid, n = t.votes.most_common(1)[0]
        if n >= cfg.confirm_frames and uid == m.user["id"]:
            t.user, t.last_verified, t.unknown_hits, t.mismatches = m.user, now, 0, 0
            t.state = "known"
            t.status = "Blink to verify" if cfg.liveness_enabled else "Recognised"

    @staticmethod
    def _reset_identity(t: Track):
        t.user, t.votes, t.marked, t.live = None, Counter(), False, False
        t.blink, t.mismatches, t.state, t.status = BlinkTracker(), 0, "pending", "Detecting..."

    def _liveness(self, frame, cfg):
        for t in self._tracks.values():
            if t.user is None or t.live:
                continue
            if not cfg.liveness_enabled:
                t.live = True
                continue
            if self._eyes is None:                           # liveness switched on while running
                self._eyes = EyeDetector()
            if t.blink.update(self._eyes.eyes_visible(frame, t.box)):
                t.live = True
                t.status = "Live - verified"

    def _mark(self, now, cfg):
        for t in self._tracks.values():
            if t.user is None or t.marked or not t.live or now < t.next_try:
                continue
            res = self.attendance.mark_attendance(t.user["id"], t.score)
            if res.status == "created":
                t.marked, t.state, t.status = True, "marked", "Attendance marked"
                self._event("success", f"Attendance marked ({res.message})", t.user, t.score)
            elif res.status == "duplicate":
                t.marked, t.state, t.status = True, "marked", "Already marked today"
                key = (t.user["id"], datetime.now().date())
                if now - self._notified.get(key, 0) > 60:                     # avoid event spam
                    self._notified[key] = now
                    self._event("info", "Already marked today", t.user, t.score)
            else:
                t.status, t.next_try = res.message or "Cannot mark", now + 3
                key = (t.user["id"], res.status)
                if now - self._notified.get(key, 0) > 30:
                    self._notified[key] = now
                    self._event("warning", res.message, t.user, t.score)

    # ------------------------------------------------------------------ overlay
    def draw(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        for t in list(self._tracks.values()):
            x1, y1, x2, y2 = t.box
            color = GREEN if t.state == "marked" else RED if t.state == "unknown" else AMBER
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            if t.user:
                title = f"{t.user['full_name']} ({t.user['unique_id']})  {t.score:.2f}"
            else:
                title = "Unknown" if t.state == "unknown" else "Detecting..."
            for i, (text, bg) in enumerate(((title, color), (t.status, (60, 60, 60)))):
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                top = y1 - (th + 10) if i == 0 else y2 + 2
                top = max(top, 0)
                cv2.rectangle(out, (x1, top), (x1 + tw + 8, top + th + 8), bg, -1)
                cv2.putText(out, text, (x1 + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
        return out
