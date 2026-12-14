"""Face detection with MTCNN (facenet-pytorch). Runs on a down-scaled copy for CPU speed."""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class FaceBox:
    box: Tuple[int, int, int, int]          # x1, y1, x2, y2 in full-frame pixels
    prob: float
    landmarks: Optional[np.ndarray] = None  # 5x2 (eyes, nose, mouth corners)

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]


class FaceDetector:
    def __init__(self, device: str = "cpu", min_face_size: int = 40):
        from facenet_pytorch import MTCNN          # lazy: keeps tests/imports light
        self.mtcnn = MTCNN(keep_all=True, min_face_size=min_face_size,
                           thresholds=[0.6, 0.7, 0.8], post_process=False, device=device)

    def detect(self, frame_bgr: np.ndarray, detect_width: int = 480,
               min_prob: float = 0.90) -> List[FaceBox]:
        h, w = frame_bgr.shape[:2]
        scale = detect_width / w if w > detect_width else 1.0
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale != 1.0 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        boxes, probs, points = self.mtcnn.detect(rgb, landmarks=True)
        if boxes is None:
            return []
        faces: List[FaceBox] = []
        for b, p, pt in zip(boxes, probs, points):
            if p is None or p < min_prob:
                continue
            x1, y1, x2, y2 = (b / scale).tolist()
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            faces.append(FaceBox((x1, y1, x2, y2), float(p), np.asarray(pt) / scale))
        return faces
