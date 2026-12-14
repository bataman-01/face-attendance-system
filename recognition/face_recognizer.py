"""FaceNet (InceptionResnetV1, VGGFace2) embeddings + the engine facade used by the app.

Any object exposing `detect(frame, detect_width, min_prob)` and `embed(frame, faces)` can be
used as an engine (the test-suite plugs in a fake one).
"""
import logging
from typing import List

import cv2
import numpy as np

from recognition.face_detector import FaceBox, FaceDetector

log = logging.getLogger(__name__)


class EngineUnavailable(RuntimeError):
    """Raised when the face-recognition models cannot be loaded."""


def crop_face(frame_bgr: np.ndarray, box, margin: float = 0.12) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    x1, y1, x2, y2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    return frame_bgr[y1:y2, x1:x2]


class FaceRecognizer:
    """Converts face crops into L2-normalised 512-d FaceNet embeddings."""

    def __init__(self, device: str = "cpu"):
        import torch
        from facenet_pytorch import InceptionResnetV1
        self.torch, self.device = torch, device
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        log.info("Loading FaceNet (VGGFace2) weights - first run downloads ~110 MB ...")
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def embed(self, frame_bgr: np.ndarray, faces: List[FaceBox]) -> np.ndarray:
        if not faces:
            return np.zeros((0, 512), dtype=np.float32)
        batch = []
        for f in faces:
            crop = cv2.cvtColor(crop_face(frame_bgr, f.box), cv2.COLOR_BGR2RGB)
            crop = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
            t = self.torch.from_numpy(crop).permute(2, 0, 1).float()
            batch.append((t - 127.5) / 128.0)                       # fixed image standardisation
        x = self.torch.stack(batch).to(self.device)
        with self.torch.no_grad():
            emb = self.model(x).cpu().numpy().astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-10
        return emb


class FaceEngine:
    def __init__(self, device: str = "cpu"):
        self.detector = FaceDetector(device)
        self.recognizer = FaceRecognizer(device)

    def detect(self, frame, detect_width=480, min_prob=0.90):
        return self.detector.detect(frame, detect_width, min_prob)

    def embed(self, frame, faces):
        return self.recognizer.embed(frame, faces)


def build_default_engine(device: str = "cpu") -> FaceEngine:
    try:
        return FaceEngine(device)
    except ImportError as exc:
        raise EngineUnavailable(
            "facenet-pytorch / torch is not installed. Run: pip install -r requirements.txt") from exc
    except Exception as exc:                                         # download failure, etc.
        raise EngineUnavailable(f"Could not load face models: {exc}") from exc
