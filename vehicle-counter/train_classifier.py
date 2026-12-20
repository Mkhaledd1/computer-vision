"""Train the vehicle classifier and compare it with a simple baseline.

    python train_classifier.py
"""
import json
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

import vehicles
from classifier import VehicleClassifier


def main():
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    xtr, ytr, xte, yte = vehicles.load()
    print(f"{len(xtr)} train / {len(xte)} test vehicle photos")

    # baseline: logistic regression on raw pixels
    raw = LogisticRegression(max_iter=2000, C=0.01).fit(xtr.reshape(len(xtr), -1) / 255, ytr)
    raw_acc = (raw.predict(xte.reshape(len(xte), -1) / 255) == yte).mean()

    clf = VehicleClassifier()
    head = LogisticRegression(max_iter=3000, C=0.5).fit(clf.features(xtr), ytr)
    pred = head.predict(clf.features(xte))
    joblib.dump(head, "checkpoints/vehicle_head.joblib")

    results = {"raw-pixel logistic regression": float(raw_acc),
               "ResNet18 transfer learning": float((pred == yte).mean()),
               "confusion matrix": confusion_matrix(yte, pred).tolist()}
    json.dump(results, open("results/classifier.json", "w"), indent=1)
    print(classification_report(yte, pred, target_names=vehicles.CLASSES, digits=3))
    print(f"raw pixels: {raw_acc:.1%}   transfer learning: {results['ResNet18 transfer learning']:.1%}")


if __name__ == "__main__":
    main()
