"""Read a photographed answer sheet: rectify, find bubbles, decide which one is filled."""
import cv2
import numpy as np

from template import CHOICES, N_QUESTIONS, RADIUS, SHEET_H, SHEET_W, bubble_centers, marker_centers


def find_markers(photo):
    """The 4 corner markers are the biggest solid, square-ish dark blobs."""
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 51, 15)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for c in contours:
        area = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if area < 300 or area > 0.01 * photo.shape[0] * photo.shape[1] or not 0.6 < w / h < 1.6:
            continue
        solidity = area / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        if solidity > 0.9 and len(approx) == 4:
            cands.append((area, c))
    if len(cands) < 4:
        return None
    centers = []
    for _, c in sorted(cands, key=lambda t: -t[0]):  # biggest first, skip inner/outer duplicates
        p = c.reshape(-1, 2).mean(0)
        if all(np.linalg.norm(p - q) > 20 for q in centers):
            centers.append(p)
        if len(centers) == 4:
            break
    if len(centers) < 4:
        return None
    pts = np.float32(centers)
    # order clockwise around the middle, starting from the top-left one
    mid = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - mid[1], pts[:, 0] - mid[0]))]
    start = int(np.argmin(pts.sum(1)))
    return np.roll(pts, -start, axis=0)


def rectify(photo):
    markers = find_markers(photo)
    if markers is None:
        return None
    H = cv2.getPerspectiveTransform(markers, marker_centers())
    return cv2.warpPerspective(photo, H, (SHEET_W, SHEET_H))


def detect_bubbles(sheet):
    """Contour detection of the printed bubbles (circles of the expected size),
    snapped to the nearest position of the template grid."""
    gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    grid = bubble_centers()
    keys, pos = list(grid), np.float32(list(grid.values()))
    found = {}
    for c in contours:
        (x, y), r = cv2.minEnclosingCircle(c)
        if 0.7 * RADIUS < r < 1.5 * RADIUS:
            k = int(np.argmin(np.linalg.norm(pos - (x, y), axis=1)))
            if np.linalg.norm(pos[k] - (x, y)) < RADIUS:
                found[keys[k]] = (x, y)
    # if a bubble's outline was not found as its own contour, use the template position
    return {k: found.get(k, grid[k]) for k in keys}, binary


def fill_ratios(binary, centers):
    """Fraction of dark pixels inside each bubble (a bit smaller than the printed ring)."""
    ratios = np.zeros((N_QUESTIONS, len(CHOICES)))
    mask = np.zeros_like(binary)
    for (q, c), (x, y) in centers.items():
        mask[:] = 0
        cv2.circle(mask, (int(x), int(y)), RADIUS - 4, 255, -1)
        ratios[q, c] = (binary[mask > 0] > 0).mean()
    return ratios


def read_answers(ratios, filled=0.45, ambiguous=0.30):
    """One answer per question, or None (blank) / 'MULTI' (two marks) for manual review."""
    answers = []
    for r in ratios:
        order = np.argsort(r)[::-1]
        top, second = r[order[0]], r[order[1]]
        if top < ambiguous:
            answers.append(None)
        elif second >= ambiguous or top < filled:
            answers.append("MULTI" if second >= ambiguous else "UNSURE")
        else:
            answers.append(CHOICES[order[0]])
    return answers


def grade(answers, key):
    return sum(a == k for a, k in zip(answers, key))


def draw(sheet, centers, answers, key):
    out = sheet.copy()
    for q, a in enumerate(answers):
        kx, ky = centers[(q, CHOICES.index(key[q]))]
        if a in (None, "MULTI", "UNSURE"):
            cv2.circle(out, (int(kx), int(ky)), RADIUS + 5, (0, 165, 255), 3)
            continue
        ax, ay = centers[(q, CHOICES.index(a))]
        color = (0, 170, 0) if a == key[q] else (0, 0, 255)
        cv2.circle(out, (int(ax), int(ay)), RADIUS + 5, color, 3)
        if a != key[q]:
            cv2.circle(out, (int(kx), int(ky)), RADIUS + 5, (0, 170, 0), 2)
    return out
