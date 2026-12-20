"""Make a junction clip from a fixed camera: vehicles drive along 3 lanes.

The vehicles are real CIFAR test photos the classifier never saw in training, pasted on a
road and moved frame by frame. The true count per class is saved next to the video.
"""
import argparse
import json
import os

import cv2
import numpy as np

import vehicles

W, H = 960, 540
SIZES = {"car": (70, 70), "bus": (120, 95), "truck": (105, 90), "motorcycle": (55, 60)}


def background(rng):
    bg = np.full((H, W, 3), (70, 120, 60), np.uint8)              # grass
    cv2.rectangle(bg, (0, 110), (W, 470), (90, 90, 90), -1)       # road
    for y in (232, 348):                                          # lane marks
        for x in range(0, W, 80):
            cv2.line(bg, (x, y), (x + 40, y), (230, 230, 230), 3)
    noise = rng.normal(0, 4, bg.shape)
    return (bg + noise).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/junction.mp4")
    ap.add_argument("--vehicles", type=int, default=40)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rng = np.random.default_rng(args.seed)
    _, _, xte, yte = vehicles.load()

    lanes = [172, 290, 408]  # lane centers (y)
    lane_speed = [6.0, 8.0, 10.0]  # same speed inside a lane, so nobody drives into the car ahead
    plan, t = [], 30
    last_in_lane = {0: -999, 1: -999, 2: -999}
    for _ in range(args.vehicles):
        lane = int(rng.integers(0, 3))
        speed = lane_speed[lane]
        start = max(t, last_in_lane[lane] + int(170 / speed) + 2)  # keep a gap in the lane
        last_in_lane[lane] = start
        k = int(rng.integers(0, len(xte)))
        plan.append({"start": start, "lane": lane, "speed": speed, "img": k,
                     "class": vehicles.CLASSES[yte[k]]})
        t += int(rng.integers(6, 16))
    n_frames = max(p["start"] for p in plan) + 200

    bg = background(rng)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (W, H))
    for f in range(n_frames):
        frame = bg.copy()
        light = 1 + 0.08 * np.sin(f / 60)  # slow change in daylight
        for p in plan:
            x = -130 + (f - p["start"]) * p["speed"]
            if f < p["start"] or x > W + 10:
                continue
            w, h = SIZES[p["class"]]
            sprite = cv2.cvtColor(cv2.resize(xte[p["img"]], (w, h), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
            x0, y0 = int(x), lanes[p["lane"]] - h // 2
            xs, xe = max(x0, 0), min(x0 + w, W)
            if xe > xs:
                frame[y0:y0 + h, xs:xe] = sprite[:, xs - x0:xe - x0]
        frame = (frame * light + rng.normal(0, 3, frame.shape)).clip(0, 255).astype(np.uint8)
        writer.write(frame)
    writer.release()

    truth = {c: sum(p["class"] == c for p in plan) for c in vehicles.CLASSES}
    json.dump({"total": len(plan), "per_class": truth, "plan": plan},
              open(args.out.rsplit(".", 1)[0] + "_truth.json", "w"), indent=1)
    print(f"Wrote {args.out}: {n_frames} frames, {len(plan)} vehicles {truth}")


if __name__ == "__main__":
    main()
