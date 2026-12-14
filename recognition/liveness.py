"""Basic liveness (anti-spoofing) check: the person must blink.

A printed photo / still image on a screen never blinks, so it cannot trigger attendance.
This is a *basic* check - it does not stop a video replay. See README > Limitations.
"""
import cv2


class BlinkTracker:
    """State machine that turns a per-frame 'eyes visible?' signal into blink events."""

    def __init__(self, min_open: int = 3, min_closed: int = 2, max_closed: int = 12):
        self.min_open, self.min_closed, self.max_closed = min_open, min_closed, max_closed
        self.open_streak = 0
        self.closed_streak = 0
        self.armed = False

    def update(self, eyes_visible: bool) -> bool:
        """Feed one frame. Returns True on the frame a complete blink is detected."""
        if eyes_visible:
            blink = self.armed and self.min_closed <= self.closed_streak <= self.max_closed
            if self.closed_streak > 0:
                self.open_streak = 0
            self.open_streak += 1
            self.closed_streak = 0
            self.armed = self.open_streak >= self.min_open or (self.armed and not blink)
            if blink:
                self.armed = False
            return blink
        if self.armed:
            self.closed_streak += 1
            if self.closed_streak > self.max_closed:    # eyes gone too long: looked away
                self.armed = False
                self.closed_streak = 0
        self.open_streak = 0
        return False


class EyeDetector:
    """Haar-cascade open-eye detector applied to the upper half of a face box."""

    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_eye.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load eye cascade: {path}")

    def eyes_visible(self, frame_bgr, box) -> bool:
        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        pad = int(0.1 * w)
        fx1, fx2 = max(0, x1 - pad), min(frame_bgr.shape[1], x2 + pad)
        fy1, fy2 = max(0, y1), min(frame_bgr.shape[0], y1 + int(0.6 * h))
        roi = frame_bgr[fy1:fy2, fx1:fx2]
        if roi.size == 0:
            return False
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        scale = 160.0 / max(gray.shape[1], 1)
        gray = cv2.equalizeHist(cv2.resize(gray, None, fx=scale, fy=scale))
        eyes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(18, 18))
        return len(eyes) > 0
