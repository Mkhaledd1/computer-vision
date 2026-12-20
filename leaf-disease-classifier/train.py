"""Compare a classical baseline with transfer learning on tomato leaf diseases.

    python train.py
Saves results/results.json, results/confusion_*.png and checkpoints/head.pt
"""
import glob
import json
import os

import cv2
import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from features import CLASSES, Backbone, color_texture_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = "data/plantvillage/raw/color"


def load_paths():
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        files = sorted(glob.glob(f"{ROOT}/Tomato___{c}/*"))
        paths += files
        labels += [i] * len(files)
    return np.array(paths), np.array(labels)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    paths, labels = load_paths()
    images = [cv2.imread(p) for p in paths]
    bad = [p for p, im in zip(paths, images) if im is None]
    if bad:  # e.g. a file that did not finish downloading: skip it instead of crashing
        print(f"Skipping {len(bad)} unreadable image(s), e.g. {bad[0]}. Re-run download_data.py to fetch them.")
        keep = np.array([im is not None for im in images])
        paths, labels = paths[keep], labels[keep]
        images = [im for im in images if im is not None]
    tr, te = train_test_split(np.arange(len(paths)), test_size=0.2, stratify=labels, random_state=0)
    print(f"{len(tr)} train / {len(te)} test images")
    results = {}

    # 1) classical baseline
    feats = np.array([color_texture_features(im) for im in images])
    scaler = StandardScaler().fit(feats[tr])
    knn = KNeighborsClassifier(n_neighbors=7).fit(scaler.transform(feats[tr]), labels[tr])
    pred_knn = knn.predict(scaler.transform(feats[te]))
    results["Color + texture features, kNN"] = accuracy_score(labels[te], pred_knn)
    plot_confusion(confusion_matrix(labels[te], pred_knn), "Classical baseline", "results/confusion_classical.png")

    # 2) transfer learning: frozen ResNet18 + new linear head
    deep = Backbone()(images)
    head = LogisticRegression(max_iter=3000, C=0.5).fit(deep[tr], labels[tr])
    pred_cnn = head.predict(deep[te])
    results["ResNet18 (frozen, ImageNet) + linear head"] = accuracy_score(labels[te], pred_cnn)
    plot_confusion(confusion_matrix(labels[te], pred_cnn), "Transfer learning", "results/confusion_transfer.png")
    torch.save({"weight": torch.tensor(head.coef_, dtype=torch.float32),
                "bias": torch.tensor(head.intercept_, dtype=torch.float32)}, "checkpoints/head.pt")

    print(classification_report(labels[te], pred_cnn, target_names=CLASSES, digits=3))
    delta = results["ResNet18 (frozen, ImageNet) + linear head"] - results["Color + texture features, kNN"]
    results["accuracy gain from transfer learning"] = delta
    json.dump(results, open("results/results.json", "w"), indent=1)
    for k, v in results.items():
        print(f"{k:45s} {v:.2%}")


if __name__ == "__main__":
    main()
