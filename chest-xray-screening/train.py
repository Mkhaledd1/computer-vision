"""Train and evaluate with a patient-level split (no patient appears in both train and test).

    python train.py
"""
import json
import os

import cv2
import joblib
import matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import CLASSES, load_table
from model import Backbone, occlusion_map, overlay

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    df = load_table()
    print(f"{len(df)} frontal X-rays from {df.patientid.nunique()} patients · "
          f"COVID-19: {df.label.sum()} · other pneumonia: {(df.label == 0).sum()}")

    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
    tr, te = next(split.split(df, df.label, groups=df.patientid))
    grays = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in df.path]

    backbone = Backbone()
    feats = backbone.embed_images(grays)
    y = df.label.values
    # class_weight='balanced' because COVID-19 images outnumber the others about 3 to 1.
    # The regularization strength C is chosen by 5-fold CV on the TRAINING patients only.
    def make_head(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
    groups = df.patientid.values[tr]
    cv_auc = {C: cross_val_score(make_head(C), feats[tr], y[tr], groups=groups, cv=GroupKFold(5),
                                 scoring="roc_auc").mean().item() for C in (0.0003, 0.001, 0.003, 0.01, 0.1)}
    best_C = max(cv_auc, key=cv_auc.get)
    print(f"cross-validation ROC AUC by C: { {k: round(v, 3) for k, v in cv_auc.items()} } -> C = {best_C}")
    head = make_head(best_C).fit(feats[tr], y[tr])
    joblib.dump(head, "checkpoints/head.joblib")

    prob = head.predict_proba(feats[te])[:, 1]
    pred = (prob > 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y[te], pred, labels=[0, 1])
    results = {
        "chosen C": best_C, "cross-validation ROC AUC (train patients)": float(cv_auc[best_C]),
        "test images": int(len(te)), "test patients": int(df.patientid.iloc[te].nunique()),
        "accuracy": float((pred == y[te]).mean()),
        "balanced accuracy": float((r[0] + r[1]) / 2),
        "ROC AUC": float(roc_auc_score(y[te], prob)),
        "COVID-19 precision": float(p[1]), "COVID-19 recall (sensitivity)": float(r[1]),
        "other pneumonia recall (specificity)": float(r[0]),
        "majority-class baseline accuracy": float(max(y[te].mean(), 1 - y[te].mean())),
        "confusion matrix [[TN, FP], [FN, TP]]": confusion_matrix(y[te], pred).tolist(),
    }
    # stretch goal: results split by a second variable (the X-ray view)
    by_view = {}
    test_df = df.iloc[te]
    for view in ("PA", "AP"):
        m = (test_df.view_group == view).values
        if m.sum() and len(set(y[te][m])) == 2:
            by_view[view] = {"images": int(m.sum()), "accuracy": float((pred[m] == y[te][m]).mean()),
                             "ROC AUC": float(roc_auc_score(y[te][m], prob[m]))}
    results["by view"] = by_view
    json.dump(results, open("results/results.json", "w"), indent=1)
    print(classification_report(y[te], pred, target_names=CLASSES, digits=3))
    print(json.dumps(results, indent=1))

    # occlusion maps for 3 correctly found COVID-19 test images
    picks = [i for i in te[(pred == 1) & (y[te] == 1)][:3]]
    tiles = []
    for i in picks:
        _, heat = occlusion_map(grays[i], backbone, head)
        tiles.append(np.hstack([cv2.cvtColor(cv2.resize(grays[i], (224, 224)), cv2.COLOR_GRAY2BGR),
                                overlay(grays[i], heat)]))
    if tiles:
        cv2.imwrite("results/occlusion_maps.png", np.vstack(tiles))

    cm = np.array(results["confusion matrix [[TN, FP], [FN, TP]]"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    for (rr, cc), v in np.ndenumerate(cm):
        ax.text(cc, rr, v, ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig("results/confusion.png", dpi=120)


if __name__ == "__main__":
    main()
