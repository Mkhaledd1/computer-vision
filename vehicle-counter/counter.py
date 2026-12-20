"""Detection with MOG2 background subtraction, simple centroid tracking, line-crossing count."""
import cv2
import numpy as np


class Track:
    def __init__(self, tid, box):
        self.id, self.box, self.prev_cx = tid, box, None
        self.missed, self.counted, self.label = 0, False, None

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w / 2, y + h / 2


class VehicleCounter:
    def __init__(self, line_x, min_area=1500, max_dist=60):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.line_x, self.min_area, self.max_dist = line_x, min_area, max_dist
        self.tracks, self.next_id = [], 0

    def detect(self, frame):
        fg = self.bg.apply(frame)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]          # drop shadows (value 127)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return fg, [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > self.min_area]

    def update(self, frame):
        """Returns (mask, tracks, list of tracks that crossed the line in this frame)."""
        mask, boxes = self.detect(frame)
        used = set()
        for t in self.tracks:
            cx, cy = t.center
            best, best_d = None, self.max_dist
            for i, (x, y, w, h) in enumerate(boxes):
                d = np.hypot(x + w / 2 - cx, y + h / 2 - cy)
                if i not in used and d < best_d:
                    best, best_d = i, d
            t.prev_cx = cx
            if best is None:
                t.missed += 1
            else:
                t.box, t.missed = boxes[best], 0
                used.add(best)
        for i, b in enumerate(boxes):
            if i not in used:
                self.tracks.append(Track(self.next_id, b))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.missed < 5]

        crossed = []
        for t in self.tracks:
            if not t.counted and t.prev_cx is not None and t.prev_cx < self.line_x <= t.center[0]:
                t.counted = True
                crossed.append(t)
        return mask, self.tracks, crossed
