"""Estimate crowd count and density over a video and raise alerts.

    python main.py --video data/plaza.mp4 --out output/plaza_density.mp4
"""
import argparse
import json
import os
from collections import deque

import cv2
import numpy as np

from density import density_map, detect_heads, edge_density, heat_overlay, level, read_video

LEVEL_COLOR = {"safe": (0, 180, 0), "caution": (0, 200, 255), "overcrowded": (0, 0, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="output/density.mp4")
    ap.add_argument("--rate-alert", type=float, default=2.0, help="people per second that counts as a fast build-up")
    ap.add_argument("--frames-dir")
    ap.add_argument("--calibration", default="calibration.json")
    args = ap.parse_args()

    frames, fps = read_video(args.video)
    truth_path = args.video.rsplit(".", 1)[0] + "_truth.json"
    truth = json.load(open(truth_path)) if os.path.exists(truth_path) else None
    cal = json.load(open(args.calibration))
    h, w = frames[0].shape[:2]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    history = deque(maxlen=int(fps * 2))  # last 2 seconds of counts
    err_blob, err_edge, levels = [], [], []
    for t, frame in enumerate(frames):
        heads = detect_heads(frame, cal["log_threshold"])
        count = len(heads)
        dmap = density_map(heads, frame.shape)
        lvl = level(dmap.max())
        history.append(count)
        rate = (history[-1] - history[0]) / (len(history) / fps) if len(history) > 1 else 0.0
        fast = rate > args.rate_alert
        levels.append(lvl)

        if truth:
            err_blob.append(abs(count - truth[t]["count"]))
            edge_count = max(0.0, cal["edge_a"] * edge_density(frame) + cal["edge_b"])
            err_edge.append(abs(edge_count - truth[t]["count"]))

        out = heat_overlay(frame, dmap)
        for x, y in heads:
            cv2.circle(out, (int(x), int(y)), 3, (255, 255, 255), -1)
        cv2.rectangle(out, (0, 0), (w, 44), (0, 0, 0), -1)
        cv2.putText(out, f"people: {count}   {lvl.upper()}", (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    LEVEL_COLOR[lvl], 2)
        cv2.putText(out, f"rate {rate:+.1f}/s" + ("  FAST BUILD-UP" if fast else ""), (w - 360, 31),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if fast else (255, 255, 255), 2)
        writer.write(out)
        if args.frames_dir and t % 10 == 0:
            cv2.imwrite(os.path.join(args.frames_dir, f"f_{t:04d}.png"), out)
    writer.release()

    print(f"Frames: {len(frames)} · safe/caution/overcrowded: "
          f"{levels.count('safe')}/{levels.count('caution')}/{levels.count('overcrowded')}")
    if truth:
        mean_true = np.mean([x["count"] for x in truth])
        print(f"Mean true count: {mean_true:.0f} people")
        print(f"LoG head detection MAE: {np.mean(err_blob):.1f} people ({np.mean(err_blob) / mean_true:.1%})")
        print(f"Edge-density baseline MAE: {np.mean(err_edge):.1f} people ({np.mean(err_edge) / mean_true:.1%})")


if __name__ == "__main__":
    main()
