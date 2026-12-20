"""Make a synthetic dashcam clip of a highway with dashed lane lines.

The car drifts left and right inside the lane, so the true lane position changes over
time. The true bottom x of each lane line is saved for every frame to measure accuracy.
"""
import argparse
import json

import cv2
import numpy as np

W, H = 960, 540
HORIZON = int(H * 0.55)


def lane_x(y, base_x, vanish_x):
    """x of a straight lane line at row y (perspective: lines meet at the vanishing point)."""
    t = (y - HORIZON) / (H - HORIZON)
    return vanish_x + (base_x - vanish_x) * t


def render(frame_idx, drift, rng, night=False):
    img = np.zeros((H, W, 3), np.uint8)
    sky = (40, 30, 20) if night else (235, 206, 135)
    img[:HORIZON] = sky
    road = 45 if night else 95
    img[HORIZON:] = (road, road, road)
    # grass on the sides
    vanish_x = W / 2 + drift * 0.3
    left_base, right_base = W * 0.18 + drift, W * 0.82 + drift
    for y in range(HORIZON, H):
        xl = int(lane_x(y, left_base - 160, vanish_x))
        xr = int(lane_x(y, right_base + 160, vanish_x))
        img[y, :max(xl, 0)] = (40, 110, 50) if not night else (20, 40, 20)
        img[y, min(xr, W):] = (40, 110, 50) if not night else (20, 40, 20)
    line_color = (200, 200, 200) if night else (250, 250, 250)
    # solid left line, dashed right line (dashes move toward the camera)
    for y in range(HORIZON + 5, H):
        t = (y - HORIZON) / (H - HORIZON)
        thick = max(1, int(10 * t))
        xl = lane_x(y, left_base, vanish_x)
        xr = lane_x(y, right_base, vanish_x)
        cv2.line(img, (int(xl - thick / 2), y), (int(xl + thick / 2), y), line_color, 1)
        phase = (1 / max(t, 0.05) * 6 - frame_idx * 0.6) % 4
        if phase < 2:
            cv2.line(img, (int(xr - thick / 2), y), (int(xr + thick / 2), y), (0, 210, 240), 1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = (img.astype(np.float32) + rng.normal(0, 6 if night else 3, img.shape)).clip(0, 255).astype(np.uint8)
    return img, float(left_base), float(right_base)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/road.mp4")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--night", action="store_true")
    args = ap.parse_args()
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng = np.random.default_rng(1)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 24, (W, H))
    truth = []
    for i in range(args.frames):
        drift = 120 * np.sin(i / 35)  # car weaves inside the lane
        frame, lx, rx = render(i, drift, rng, args.night)
        writer.write(frame)
        truth.append([lx, rx])
    writer.release()
    json.dump(truth, open(args.out.rsplit(".", 1)[0] + "_truth.json", "w"))
    print(f"Wrote {args.out} ({args.frames} frames)")


if __name__ == "__main__":
    main()
