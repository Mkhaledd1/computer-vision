"""Make synthetic 'phone photos' of a page so the project runs without your own photos.

Each sample is a white page with text, placed at a random angle on a textured table,
with uneven lighting and noise. The true corners are saved so we can measure accuracy.
"""
import argparse
import json
import os

import cv2
import numpy as np


def make_page(w=600, h=800, rng=None):
    page = np.full((h, w, 3), 245, np.uint8)
    cv2.putText(page, "CSE381 Computer Vision", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2)
    y = 140
    while y < h - 40:
        x = 40
        while x < w - 60:
            word = int(rng.integers(30, 110))
            if x + word > w - 40:
                break
            cv2.rectangle(page, (x, y), (x + word, y + 12), (40, 40, 40), -1)
            x += word + int(rng.integers(12, 20))
        y += 32
    return page


def make_photo(rng, size=(1000, 1300)):
    W, H = size
    # wooden-ish table: smooth noise + stripes
    table = rng.normal(0, 1, (H // 20, W // 20)).astype(np.float32)
    table = cv2.resize(table, (W, H), interpolation=cv2.INTER_CUBIC)
    stripes = np.sin(np.linspace(0, 40, W))[None, :] * 0.5
    base = (table + stripes) * 12 + 110
    photo = np.dstack([base * 0.55, base * 0.8, base]).clip(0, 255).astype(np.uint8)

    page = make_page(rng=rng)
    h, w = page.shape[:2]
    cx, cy = W / 2 + rng.uniform(-80, 80), H / 2 + rng.uniform(-80, 80)
    scale = rng.uniform(0.95, 1.2)
    angle = np.deg2rad(rng.uniform(-25, 25))
    rect = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]) * scale
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = rect @ R.T + [cx, cy]
    corners += rng.uniform(-40, 40, corners.shape)  # perspective tilt
    corners = corners.astype(np.float32)
    margin = 30
    if (corners.min() < margin or corners[:, 0].max() > W - margin
            or corners[:, 1].max() > H - margin):
        return make_photo(rng, size)  # page would leave the frame: try again

    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, corners)
    warped = cv2.warpPerspective(page, Hm, (W, H))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Hm, (W, H))
    photo[mask > 0] = warped[mask > 0]

    # uneven lighting + sensor noise
    xx, yy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    light = 1.0 - 0.35 * (xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1)) ** 2
    photo = (photo * light[..., None] + rng.normal(0, 4, photo.shape)).clip(0, 255).astype(np.uint8)
    return photo, corners


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="samples")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    truth = {}
    for i in range(args.n):
        photo, corners = make_photo(rng)
        name = f"doc_{i:02d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), photo)
        truth[name] = corners.tolist()
    with open(os.path.join(args.out, "corners.json"), "w") as f:
        json.dump(truth, f, indent=1)
    print(f"Wrote {args.n} photos to {args.out}/")


if __name__ == "__main__":
    main()
