"""Classical lane detection: Canny + ROI + HoughLinesP + left/right split + smoothing."""
import cv2
import numpy as np


def roi_mask(shape, top_y_ratio=0.6, top_width_ratio=0.12):
    """Trapezoid in front of the car; everything else is ignored."""
    h, w = shape[:2]
    top = int(h * top_y_ratio)
    half = int(w * top_width_ratio)
    poly = np.array([[(0, h), (w // 2 - half, top), (w // 2 + half, top), (w, h)]], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, poly, 255)
    return mask


def detect_segments(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150)
    edges &= roi_mask(frame.shape)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=25, maxLineGap=60)
    return edges, ([] if lines is None else lines.reshape(-1, 4))


def fit_side(segments, y_bottom, y_top):
    """Fit x = a*y + b through all segment end points, return the line from bottom to top."""
    if len(segments) == 0:
        return None
    pts = np.array(segments, dtype=np.float32).reshape(-1, 2)
    a, b = np.polyfit(pts[:, 1], pts[:, 0], 1)
    return np.array([a * y_bottom + b, y_bottom, a * y_top + b, y_top], np.float32)


class LaneDetector:
    def __init__(self, smoothing=0.8, min_slope=0.4):
        self.smoothing = smoothing  # 0 = no memory, close to 1 = very smooth
        self.min_slope = min_slope  # ignore almost-horizontal segments
        self.left = None
        self.right = None

    def _smooth(self, old, new):
        if new is None:
            return old
        if old is None:
            return new
        return self.smoothing * old + (1 - self.smoothing) * new

    def process(self, frame):
        h, w = frame.shape[:2]
        _, segs = detect_segments(frame)
        left, right = [], []
        for x1, y1, x2, y2 in segs:
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) < self.min_slope:
                continue
            mid_x = (x1 + x2) / 2
            if slope < 0 and mid_x < w / 2:
                left.append([(x1, y1), (x2, y2)])
            elif slope > 0 and mid_x > w / 2:
                right.append([(x1, y1), (x2, y2)])
        y_top = int(h * 0.62)
        self.left = self._smooth(self.left, fit_side(left, h, y_top))
        self.right = self._smooth(self.right, fit_side(right, h, y_top))
        return self.left, self.right

    def offset(self, width):
        """Car offset from lane center as a fraction of lane width (+ = car is right of center)."""
        if self.left is None or self.right is None:
            return None
        lane_center = (self.left[0] + self.right[0]) / 2
        lane_width = self.right[0] - self.left[0]
        return (width / 2 - lane_center) / lane_width


def draw(frame, left, right, offset=None, warn_at=0.15):
    out = frame.copy()
    if left is not None and right is not None:
        poly = np.array([[left[0], left[1]], [left[2], left[3]],
                         [right[2], right[3]], [right[0], right[1]]], np.int32)
        overlay = out.copy()
        cv2.fillPoly(overlay, [poly], (0, 180, 0))
        out = cv2.addWeighted(overlay, 0.3, out, 0.7, 0)
    for line in (left, right):
        if line is not None:
            x1, y1, x2, y2 = line.astype(int)
            cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), 6)
    if offset is not None:
        warn = abs(offset) > warn_at
        text = f"offset {offset:+.2f}" + ("  LANE DEPARTURE!" if warn else "")
        cv2.putText(out, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255) if warn else (255, 255, 255), 2)
    return out
