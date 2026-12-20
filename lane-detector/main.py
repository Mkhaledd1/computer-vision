"""Run lane detection on a video.

    python main.py --video data/road.mp4 --out output/road_lanes.mp4
"""
import argparse
import json
import os

import cv2
import numpy as np

from lanes import LaneDetector, draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="output/lanes.mp4")
    ap.add_argument("--smoothing", type=float, default=0.8)
    ap.add_argument("--frames-dir", help="also save every 10th frame as PNG here")
    args = ap.parse_args()

    truth_path = args.video.rsplit(".", 1)[0] + "_truth.json"
    truth = json.load(open(truth_path)) if os.path.exists(truth_path) else None

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    det = LaneDetector(smoothing=args.smoothing)
    i, both, errors, warnings = 0, 0, [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        left, right = det.process(frame)
        off = det.offset(w)
        if left is not None and right is not None:
            both += 1
            if truth:
                errors += [abs(left[0] - truth[i][0]), abs(right[0] - truth[i][1])]
        if off is not None and abs(off) > 0.15:
            warnings += 1
        out = draw(frame, left, right, off)
        writer.write(out)
        if args.frames_dir and i % 10 == 0:
            cv2.imwrite(os.path.join(args.frames_dir, f"frame_{i:04d}.png"), out)
        i += 1
    writer.release()

    print(f"Frames: {i} · both lanes found: {both / max(i, 1):.1%} · departure warnings: {warnings}")
    if errors:
        print(f"Mean lane position error at the bottom of the frame: {np.mean(errors):.1f} px")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
