"""Document scanner: find the page in a photo, flatten it, and make it look scanned."""
import cv2
import numpy as np


def order_corners(pts):
    """Return the 4 corners in order: top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _quad_from_mask(mask, min_area):
    """Biggest 4-corner shape in a binary mask, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < min_area:
            break
        hull = cv2.convexHull(c)  # closes small gaps in the outline
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(approx) == 4:
                return order_corners(approx)
    return None


def find_page_corners(image):
    """Find the 4 corners of the biggest page-like shape. Returns None if not found.

    Tries two ideas: (1) Canny edges of the page outline, (2) the page is the brightest
    big region (Otsu threshold). The first one that gives a 4-corner shape wins.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    min_area = 0.1 * image.shape[0] * image.shape[1]
    kernel = np.ones((5, 5), np.uint8)

    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
    corners = _quad_from_mask(edges, min_area)
    if corners is not None:
        return corners

    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel, iterations=5)
    return _quad_from_mask(bright, min_area)


def warp_page(image, corners):
    """Warp the page so it fills the output image (top-down view)."""
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                      dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, H, (width, height))


def scan_look(page):
    """Adaptive threshold for a clean black-and-white 'scanned' look."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 21, 10)


def draw_corners(image, corners):
    out = image.copy()
    cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), 4)
    for x, y in corners:
        cv2.circle(out, (int(x), int(y)), 10, (0, 0, 255), -1)
    return out
