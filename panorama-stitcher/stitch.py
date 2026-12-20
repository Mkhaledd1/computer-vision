"""Stitch N overlapping photos (in any order) into one panorama.

    python stitch.py --images photos/budapest --out output/budapest.jpg
"""
import argparse
import glob
import os

import cv2
import numpy as np

from homography import features, pair_homography


def cylindrical(image, f):
    """Project a photo onto a cylinder so a rotating-camera series lines up with less stretching."""
    h, w = image.shape[:2]
    ys, xs = np.indices((h, w), dtype=np.float32)
    theta, height = (xs - w / 2) / f, (ys - h / 2) / f
    map_x = f * np.tan(theta) + w / 2
    map_y = f * height / np.cos(theta) + h / 2
    out = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.remap(np.full((h, w), 255, np.uint8), map_x, map_y, cv2.INTER_NEAREST)
    return out, mask


def find_order(feats, min_inliers=40):
    """Automatic ordering: link every pair that shares enough inliers, then pick the image
    with the most links as the center and grow a tree outwards (best links first)."""
    n = len(feats)
    H, stats = {}, {}
    for i in range(n):
        for j in range(i + 1, n):
            Hij, s = pair_homography(feats[i], feats[j])
            if Hij is not None and s["inliers"] >= min_inliers:
                H[(i, j)], H[(j, i)] = Hij, np.linalg.inv(Hij)
                stats[(i, j)] = s
    score = np.zeros(n)
    for (i, j), s in stats.items():
        score[i] += s["inliers"]
        score[j] += s["inliers"]
    center = int(np.argmax(score))
    to_center = {center: np.eye(3)}
    edges = sorted(stats.items(), key=lambda kv: -kv[1]["inliers"])
    changed = True
    while changed:
        changed = False
        for (i, j), _ in edges:
            for a, b in ((i, j), (j, i)):
                if b in to_center and a not in to_center:
                    to_center[a] = to_center[b] @ H[(a, b)]
                    changed = True
    return center, to_center, stats


def warp_all(images, masks, to_center):
    corners = []
    for k, Hk in to_center.items():
        h, w = images[k].shape[:2]
        c = cv2.perspectiveTransform(np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]]), Hk)
        corners.append(c.reshape(-1, 2))
    allc = np.vstack(corners)
    x0, y0 = np.floor(allc.min(0)).astype(int)
    x1, y1 = np.ceil(allc.max(0)).astype(int)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    size = (x1 - x0, y1 - y0)
    warped = {}
    for k, Hk in to_center.items():
        # warpPerspective does inverse warping: for every output pixel it looks up the source pixel
        img = cv2.warpPerspective(images[k], T @ Hk, size)
        m = cv2.warpPerspective(masks[k], T @ Hk, size, flags=cv2.INTER_NEAREST)
        warped[k] = (img, m)
    return warped, size


def feather_blend(warped, size):
    """Each pixel is a weighted mix; the weight grows with distance from the photo's edge."""
    acc = np.zeros((size[1], size[0], 3), np.float32)
    wsum = np.zeros((size[1], size[0]), np.float32)
    for img, m in warped.values():
        w = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
        acc += img.astype(np.float32) * w[..., None]
        wsum += w
    out = (acc / np.maximum(wsum, 1e-6)[..., None]).clip(0, 255).astype(np.uint8)
    out[wsum == 0] = 0
    return out


def crop_black(pano):
    ys, xs = np.nonzero(pano.max(axis=2) > 0)
    return pano[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="folder with the overlapping photos")
    ap.add_argument("--out", default="output/panorama.jpg")
    ap.add_argument("--focal", type=float, default=1.0, help="cylinder focal length as a fraction of width; 0 = flat")
    ap.add_argument("--shuffle", action="store_true", help="shuffle input order to show auto-ordering works")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.png")))
    if args.shuffle:
        np.random.default_rng(0).shuffle(paths)
    print("Input order:", [os.path.basename(p) for p in paths])
    images, masks = [], []
    for p in paths:
        im = cv2.imread(p)
        if args.focal > 0:
            im, m = cylindrical(im, args.focal * im.shape[1])
        else:
            m = np.full(im.shape[:2], 255, np.uint8)
        images.append(im)
        masks.append(m)

    feats = [features(im) for im in images]
    center, to_center, stats = find_order(feats)
    for (i, j), s in sorted(stats.items()):
        print(f"  {os.path.basename(paths[i])} <-> {os.path.basename(paths[j])}: "
              f"{s['inliers']}/{s['matches']} inliers ({s['inliers'] / s['matches']:.1%}), "
              f"reprojection error {s['reproj_err_px']:.2f} px")
    print(f"Center image: {os.path.basename(paths[center])} · stitched {len(to_center)}/{len(paths)} photos")

    warped, size = warp_all(images, masks, to_center)
    pano = crop_black(feather_blend(warped, size))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, pano)
    total_in = sum(s["inliers"] for s in stats.values())
    total_m = sum(s["matches"] for s in stats.values())
    errs = [s["reproj_err_px"] for s in stats.values()]
    print(f"RANSAC inliers: {total_in}/{total_m} ({total_in / total_m:.1%}) · mean reprojection error "
          f"{np.mean(errs):.2f} px · panorama {pano.shape[1]}x{pano.shape[0]} px -> {args.out}")


if __name__ == "__main__":
    main()
