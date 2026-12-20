"""Calibrate both estimators on a labeled clip (NOT the clip used for testing).

    python calibrate.py --video data/calib.mp4
Writes calibration.json: the edge-baseline line fit and the best LoG threshold.
"""
import argparse
import json

import numpy as np

from density import detect_heads, edge_density, read_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    args = ap.parse_args()
    frames, _ = read_video(args.video)
    truth = json.load(open(args.video.rsplit(".", 1)[0] + "_truth.json"))
    idx = range(0, len(frames), 10)
    counts = np.array([truth[i]["count"] for i in idx])

    a, b = np.polyfit([edge_density(frames[i]) for i in idx], counts, 1)
    best = min(np.arange(6, 20, 0.5),
               key=lambda t: np.mean([abs(len(detect_heads(frames[i], t)) - c) for i, c in zip(idx, counts)]))
    json.dump({"edge_a": float(a), "edge_b": float(b), "log_threshold": float(best)},
              open("calibration.json", "w"), indent=1)
    print(f"edge baseline: count = {a:.0f} * edge_density + {b:.0f} · LoG threshold: {best}")


if __name__ == "__main__":
    main()
