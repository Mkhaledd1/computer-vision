"""Count and classify vehicles in a fixed-camera video.

    python main.py --video data/junction.mp4 --out output/junction_counted.mp4
"""
import argparse
import json
import os
from collections import Counter

import cv2

from classifier import VehicleClassifier
from counter import VehicleCounter
from vehicles import CLASSES

COLORS = {"car": (0, 200, 255), "bus": (255, 120, 0), "truck": (0, 0, 255), "motorcycle": (200, 0, 200)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="output/counted.mp4")
    ap.add_argument("--frames-dir", help="save every 5th frame as PNG here (for a GIF)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.frames_dir:
        os.makedirs(args.frames_dir, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))

    clf = VehicleClassifier("checkpoints/vehicle_head.joblib")
    counter = VehicleCounter(line_x=w // 2)
    tally, f = Counter(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        _, tracks, crossed = counter.update(frame)
        for t in crossed:
            x, y, bw, bh = t.box
            crop = cv2.cvtColor(frame[y:y + bh, x:x + bw], cv2.COLOR_BGR2RGB)
            t.label = clf.predict([crop])[0]
            tally[t.label] += 1
        out = frame.copy()
        cv2.line(out, (w // 2, 100), (w // 2, 480), (0, 255, 255), 2)
        for t in tracks:
            x, y, bw, bh = t.box
            color = COLORS.get(t.label, (255, 255, 255))
            cv2.rectangle(out, (x, y), (x + bw, y + bh), color, 2)
            if t.label:
                cv2.putText(out, t.label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        text = "  ".join(f"{c}: {tally[c]}" for c in CLASSES) + f"  | total: {sum(tally.values())}"
        cv2.rectangle(out, (0, 0), (w, 40), (0, 0, 0), -1)
        cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        writer.write(out)
        if args.frames_dir and f % 5 == 0:
            cv2.imwrite(os.path.join(args.frames_dir, f"f_{f:04d}.png"), out)
        f += 1
    writer.release()

    print("Counted:", dict(tally), "total", sum(tally.values()))
    truth_path = args.video.rsplit(".", 1)[0] + "_truth.json"
    if os.path.exists(truth_path):
        truth = json.load(open(truth_path))
        print("True:   ", truth["per_class"], "total", truth["total"])
        print(f"Count accuracy: {1 - abs(sum(tally.values()) - truth['total']) / truth['total']:.1%}")
        per_class_err = sum(abs(tally[c] - truth["per_class"][c]) for c in CLASSES)
        print(f"Per-class count error (sum over classes): {per_class_err}")


if __name__ == "__main__":
    main()
