"""Runtime-configurable settings persisted in the database."""
import threading
from dataclasses import dataclass

from sqlalchemy import select

from database.models import Setting

# key: (default, type, min, max)
SPEC = {
    "recognition_threshold": (0.60, float, 0.30, 0.95),   # cosine similarity needed to accept a match
    "recognition_margin":    (0.05, float, 0.00, 0.30),   # best match must beat 2nd-best user by this
    "liveness_enabled":      (True, bool, None, None),    # require a blink before marking
    "camera_index":          (0, int, 0, 10),
    "infer_interval":        (0.20, float, 0.05, 2.0),    # seconds between detection passes
    "reverify_seconds":      (6.0, float, 1.0, 120.0),    # re-embed a tracked face every N seconds
    "late_grace_minutes":    (15, int, 0, 240),
    "min_samples":           (3, int, 1, 10),             # face samples required to register
    "detect_width":          (480, int, 240, 1280),
    "min_face_px":           (60, int, 30, 400),
    "confirm_frames":        (2, int, 1, 6),              # consecutive matches before accepting
}


@dataclass(frozen=True)
class RuntimeConfig:
    recognition_threshold: float
    recognition_margin: float
    liveness_enabled: bool
    camera_index: int
    infer_interval: float
    reverify_seconds: float
    late_grace_minutes: int
    min_samples: int
    detect_width: int
    min_face_px: int
    confirm_frames: int


def _coerce(key, raw):
    default, typ, lo, hi = SPEC[key]
    if typ is bool:
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)
    try:
        val = typ(raw)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid value for {key.replace('_', ' ')}")
    if (lo is not None and val < lo) or (hi is not None and val > hi):
        raise ValueError(f"{key.replace('_', ' ').capitalize()} must be between {lo} and {hi}")
    return val


class SettingsService:
    def __init__(self, db):
        self.db = db
        self._lock = threading.Lock()
        self._cache: dict | None = None

    def _load(self) -> dict:
        with self.db.session() as s:
            stored = {r.key: r.value for r in s.scalars(select(Setting))}
        values = {}
        for key, (default, *_rest) in SPEC.items():
            try:
                values[key] = _coerce(key, stored[key]) if key in stored else default
            except ValueError:
                values[key] = default
        return values

    def all(self) -> dict:
        with self._lock:
            if self._cache is None:
                self._cache = self._load()
            return dict(self._cache)

    def snapshot(self) -> RuntimeConfig:
        return RuntimeConfig(**self.all())

    def update(self, changes: dict) -> None:
        clean = {k: _coerce(k, v) for k, v in changes.items() if k in SPEC}
        with self.db.session() as s:
            for key, val in clean.items():
                row = s.get(Setting, key)
                text = ("true" if val else "false") if isinstance(val, bool) else str(val)
                if row:
                    row.value = text
                else:
                    s.add(Setting(key=key, value=text))
        with self._lock:
            self._cache = None
