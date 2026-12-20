"""Two crowd estimators and the density / alert logic.

1. Classical baseline: edge density. More people = more edges. One number per frame,
   turned into a count with a straight-line fit on labeled calibration frames.
2. Head detection: seen from above, heads are small dark round spots. A Laplacian of
   Gaussian (LoG) filter responds strongly to spots of that size; every local maximum
   above a threshold is one head. This gives positions, so we can build a density map.
"""
import cv2
import numpy as np

HEAD_SIGMA = 4.0  # about head radius / sqrt(2) in pixels


def edge_density(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 140)
    return float((edges > 0).mean())


def log_response(frame, sigma=HEAD_SIGMA):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.Laplacian(blur, cv2.CV_32F) * sigma ** 2  # dark spot -> high positive value


def detect_heads(frame, threshold, sigma=HEAD_SIGMA):
    r = log_response(frame, sigma)
    peaks = (r == cv2.dilate(r, np.ones((9, 9), np.uint8))) & (r > threshold)
    ys, xs = np.nonzero(peaks)
    return np.stack([xs, ys], axis=1).astype(np.float32)


def density_map(points, shape, cell=60, sigma=1.0):
    """People per cell (cell x cell pixels), lightly smoothed."""
    h, w = shape[:2]
    grid = np.zeros((int(np.ceil(h / cell)), int(np.ceil(w / cell))), np.float32)
    for x, y in points:
        grid[min(int(y // cell), grid.shape[0] - 1), min(int(x // cell), grid.shape[1] - 1)] += 1
    return cv2.GaussianBlur(grid, (0, 0), sigma) if sigma else grid


def level(peak_density, caution=4, danger=6):
    """'safe' / 'caution' / 'overcrowded' from the busiest cell (people per cell)."""
    if peak_density >= danger:
        return "overcrowded"
    return "caution" if peak_density >= caution else "safe"


def heat_overlay(frame, dmap, vmax=8):
    heat = cv2.resize(dmap, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap((np.clip(heat / vmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, 0.55, heat, 0.45, 0)


def read_video(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames, cap.get(cv2.CAP_PROP_FPS) or 15
        frames.append(f)
