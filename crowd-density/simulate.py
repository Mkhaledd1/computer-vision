"""Overhead crowd simulator (top-down camera over a plaza).

People are drawn as a dark head on lighter shoulders, with random clothing colors,
small size changes and slight blur. A crowd builds up over time, then thins out,
so both the count and its rate of change are known exactly for every frame.
"""
import argparse
import json
import os

import cv2
import numpy as np

W, H = 960, 540


def ground(rng):
    g = rng.normal(0, 1, (H // 12, W // 12)).astype(np.float32)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    base = (g * 8 + 175)[..., None] * np.array([0.95, 0.98, 1.0])
    img = base.clip(0, 255).astype(np.uint8)
    for x in range(0, W, 120):  # paving lines
        cv2.line(img, (x, 0), (x, H), (150, 150, 150), 2)
    return img


def draw_person(img, x, y, scale, angle, color, rng):
    s = scale
    axes = (int(15 * s), int(8 * s))
    cv2.ellipse(img, (int(x), int(y)), axes, angle, 0, 360, color, -1)                 # shoulders
    hair = int(rng.integers(15, 60))
    cv2.circle(img, (int(x), int(y)), int(6.5 * s), (hair, hair, hair + 5), -1)        # head


def crowd_size(t, n_frames, peak):
    """Number of people over time: rises, stays at peak, then falls."""
    p = t / n_frames
    return int(round(peak * np.clip(np.interp(p, [0, 0.45, 0.65, 1], [0.05, 1, 1, 0.3]), 0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/plaza.mp4")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--peak", type=int, default=420)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bg = ground(rng)

    # A pool of people. Each one has a home spot that drifts slowly; denser near a 'stage'.
    pool = args.peak
    stage = np.array([rng.uniform(0.3, 0.7) * W, rng.uniform(0.35, 0.65) * H])
    homes = np.vstack([rng.normal(stage, [170, 110], (pool // 2, 2)),
                       rng.uniform([20, 20], [W - 20, H - 20], (pool - pool // 2, 2))])
    homes = homes[np.argsort(np.linalg.norm(homes - stage, axis=1))]  # people near the stage arrive first
    homes = np.clip(homes, 15, [W - 15, H - 15])
    scales = rng.uniform(0.85, 1.15, pool)
    angles = rng.uniform(0, 180, pool)
    colors = rng.integers(40, 230, (pool, 3))
    phase = rng.uniform(0, 2 * np.pi, (pool, 2))

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    truth = []
    for t in range(args.frames):
        n = crowd_size(t, args.frames, pool)
        frame = bg.copy()
        pts = []
        for i in range(n):
            x, y = homes[i] + 4 * np.sin(t / 10 + phase[i])
            draw_person(frame, x, y, scales[i], angles[i], tuple(int(c) for c in colors[i]), rng)
            pts.append([float(x), float(y)])
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
        frame = (frame + rng.normal(0, 3, frame.shape)).clip(0, 255).astype(np.uint8)
        writer.write(frame)
        truth.append({"count": n, "heads": pts})
    writer.release()
    json.dump(truth, open(args.out.rsplit(".", 1)[0] + "_truth.json", "w"))
    print(f"Wrote {args.out}: {args.frames} frames, peak {max(x['count'] for x in truth)} people")


if __name__ == "__main__":
    main()
