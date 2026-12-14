import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app                                   # noqa: E402
from database.models import User                             # noqa: E402
from recognition.face_detector import FaceBox                # noqa: E402

DIM = 512


def unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def jitter(v: np.ndarray, seed: int, scale: float = 0.01) -> np.ndarray:
    w = v + np.random.default_rng(seed).normal(scale=scale, size=DIM).astype(np.float32)
    return w / np.linalg.norm(w)


class FakeEngine:
    """Stands in for MTCNN + FaceNet. `scene` = [(box, embedding), ...] currently 'in front of the camera'."""

    def __init__(self):
        self.scene = []

    def detect(self, frame, detect_width=480, min_prob=0.9):
        return [FaceBox(b, 0.99) for b, _ in self.scene]

    def embed(self, frame, faces):
        if not faces:
            return np.zeros((0, DIM), np.float32)
        return np.stack([next(e for b, e in self.scene if b == f.box) for f in faces])


class FakeCapture:
    def __init__(self, opened=True):
        self.opened = opened
        self.frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)

    def isOpened(self): return self.opened
    def set(self, *a): return True
    def read(self): return (True, self.frame.copy())
    def release(self): self.opened = False


class Client:
    """Test client wrapper that logs in and sends the CSRF token automatically."""

    def __init__(self, app):
        self.c = app.test_client()
        self.app = app

    def token(self):
        with self.c.session_transaction() as s:
            return s.get("csrf", "")

    def login(self, user="admin", pw="admin123"):
        self.c.get("/login")
        return self.c.post("/login", data={"username": user, "password": pw, "csrf_token": self.token()})

    def get(self, url, **kw): return self.c.get(url, **kw)

    def send(self, method, url, data=None):
        h = {"X-CSRFToken": self.token()}
        return getattr(self.c, method)(url, json=data, headers=h)

    def post(self, url, data=None): return self.send("post", url, data)
    def put(self, url, data=None): return self.send("put", url, data)
    def delete(self, url): return self.send("delete", url)


@pytest.fixture()
def app(tmp_path):
    engine = FakeEngine()
    application = create_app({"DATA_DIR": tmp_path / "data", "EXPORT_DIR": tmp_path / "exports",
                              "LOG_DIR": tmp_path / "logs", "TESTING": True},
                             engine_factory=lambda: engine, camera_factory=lambda idx: FakeCapture())
    application.fake_engine = engine
    yield application
    ext = application.extensions["fas"]
    ext.recognition.stop()
    ext.camera.stop()
    ext.db.dispose()


@pytest.fixture()
def ext(app): return app.extensions["fas"]


@pytest.fixture()
def client(app):
    c = Client(app)
    assert c.login().status_code == 302
    return c


@pytest.fixture()
def make_user(app):
    ext = app.extensions["fas"]

    def _make(unique_id, name, dept, seed, samples=3):
        base = unit(seed)
        embs = np.stack([jitter(base, seed * 100 + i) for i in range(samples)])
        with ext.db.session() as s:
            u = User(unique_id=unique_id, full_name=name, department=dept,
                     face_embedding=ext.crypto.encrypt_array(embs), sample_count=samples,
                     consent_at=datetime.now())
            s.add(u)
            s.flush()
            uid = u.id
        ext.embeddings.refresh()
        return uid, base
    return _make
