"""Feature matching and RANSAC homography, written out step by step."""
import cv2
import numpy as np

SIFT = cv2.SIFT_create(nfeatures=4000)


def features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return SIFT.detectAndCompute(gray, None)


def match(desc_a, desc_b, ratio=0.75):
    """Lowe's ratio test: keep a match only if it is clearly better than the second best."""
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
    return [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]


def dlt_homography(src, dst):
    """Direct Linear Transform: solve for H from >= 4 point pairs (with normalization)."""
    def normalize(p):
        mean, scale = p.mean(0), np.sqrt(2) / (np.linalg.norm(p - p.mean(0), axis=1).mean() + 1e-9)
        T = np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1]])
        ph = np.c_[p, np.ones(len(p))] @ T.T
        return ph[:, :2], T

    s, Ts = normalize(src)
    d, Td = normalize(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def project(H, pts):
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return ph[:, :2] / ph[:, 2:3]


def ransac_homography(src, dst, threshold=3.0, iterations=2000, seed=0):
    """RANSAC: fit H to 4 random matches many times, keep the one most matches agree with."""
    rng = np.random.default_rng(seed)
    best = np.zeros(len(src), bool)
    if len(src) < 4:
        return None, best
    for _ in range(iterations):
        idx = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt_homography(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        inliers = np.linalg.norm(project(H, src) - dst, axis=1) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 4:
        return None, best
    return dlt_homography(src[best], dst[best]), best  # refit on all inliers


def pair_homography(feat_a, feat_b):
    """H that maps image a into image b, plus stats."""
    (kp_a, d_a), (kp_b, d_b) = feat_a, feat_b
    matches = match(d_a, d_b)
    src = np.float64([kp_a[m.queryIdx].pt for m in matches])
    dst = np.float64([kp_b[m.trainIdx].pt for m in matches])
    H, inl = ransac_homography(src, dst)
    err = float(np.linalg.norm(project(H, src[inl]) - dst[inl], axis=1).mean()) if H is not None else None
    return H, {"matches": len(matches), "inliers": int(inl.sum()), "reproj_err_px": err}
