"""Diagnose one leaf photo with the trained model.

    python predict.py path/to/leaf.jpg
"""
import sys

import cv2
import torch

from features import CLASSES, Backbone


def load_model():
    head = torch.load("checkpoints/head.pt")
    return Backbone(), head


def predict(bgr, backbone, head):
    feat = torch.from_numpy(backbone([bgr]))
    probs = torch.softmax(feat @ head["weight"].T + head["bias"], dim=1)[0]
    return {c: float(p) for c, p in zip(CLASSES, probs)}


if __name__ == "__main__":
    backbone, head = load_model()
    probs = predict(cv2.imread(sys.argv[1]), backbone, head)
    for c, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        print(f"{c:15s} {p:.1%}")
