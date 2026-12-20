"""Train and compare the three classifiers.

    python train.py                  # all three
    python train.py --only cnn --epochs 12
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.neighbors import KNeighborsClassifier

import data
from models import build, hog_features, to_tensor


def augment(x):
    """Small random shifts and rotations, like different handwriting."""
    angle = (torch.rand(len(x)) - 0.5) * 0.3
    shift = (torch.rand(len(x), 2) - 0.5) * 0.2
    theta = torch.zeros(len(x), 2, 3)
    theta[:, 0, 0] = theta[:, 1, 1] = torch.cos(angle)
    theta[:, 0, 1], theta[:, 1, 0] = -torch.sin(angle), torch.sin(angle)
    theta[:, :, 2] = shift
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    return nn.functional.grid_sample(x, grid, align_corners=False)


def evaluate(model, x, y, batch=512):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            preds.append(model(x[i:i + batch]).argmax(1))
    return torch.cat(preds).numpy()


def train_net(name, xtr, ytr, xte, yte, epochs, lr):
    model = build(name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (len(xtr) // 128 + 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        t0, total = time.time(), 0.0
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            loss = loss_fn(model(augment(xtr[idx])), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        acc = (evaluate(model, xte, yte) == yte.numpy()).mean()
        print(f"[{name}] epoch {ep + 1}/{epochs} loss {total / len(xtr):.3f} test acc {acc:.3%} ({time.time() - t0:.0f}s)")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["knn", "cnn", "resnet"])
    ap.add_argument("--epochs", type=int, default=0, help="0 = default per model")
    args = ap.parse_args()
    torch.manual_seed(0)
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    xtr, ytr, xte, yte = data.load()
    results = json.load(open("results/results.json")) if os.path.exists("results/results.json") else {}

    if args.only in (None, "knn"):
        knn = KNeighborsClassifier(n_neighbors=5).fit(hog_features(xtr), ytr)
        pred = knn.predict(hog_features(xte))
        results["HOG + kNN (classical baseline)"] = float((pred == yte).mean())
        print(f"[knn] test acc {results['HOG + kNN (classical baseline)']:.3%}")

    ttr, tte = to_tensor(xtr), to_tensor(xte)
    ltr, lte = torch.from_numpy(ytr), torch.from_numpy(yte)
    for name, label, epochs, lr in [("cnn", "CNN from scratch", 15, 3e-3),
                                    ("resnet", "ResNet18 transfer learning (ImageNet)", 6, 1e-3)]:
        if args.only not in (None, name):
            continue
        model = train_net(name, ttr, ltr, tte, lte, args.epochs or epochs, lr)
        pred = evaluate(model, tte, lte)
        results[label] = float((pred == yte).mean())
        torch.save(model.state_dict(), f"checkpoints/{name}.pt")
        np.save(f"results/{name}_test_pred.npy", pred)

    json.dump(results, open("results/results.json", "w"), indent=1)
    print("\nTest accuracy (3,360 images from writers not seen in training):")
    for k, v in results.items():
        print(f"  {k:42s} {v:.2%}")


if __name__ == "__main__":
    main()
