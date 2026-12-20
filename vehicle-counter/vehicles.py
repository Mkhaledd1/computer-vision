"""Vehicle photos for the classifier: car, bus, truck, motorcycle.

car and truck come from CIFAR-10, bus and motorcycle from CIFAR-100 (University of Toronto).
"""
import numpy as np
from torchvision import datasets

CLASSES = ["car", "bus", "truck", "motorcycle"]


def load(root="data", per_class_train=500):
    """Returns x_train, y_train, x_test, y_test (32x32 RGB uint8). Balanced classes."""
    c10_tr = datasets.CIFAR10(root, train=True, download=True)
    c10_te = datasets.CIFAR10(root, train=False, download=True)
    c100_tr = datasets.CIFAR100(root, train=True, download=True)
    c100_te = datasets.CIFAR100(root, train=False, download=True)
    sources = {  # class -> (train set, test set, label in that set)
        "car": (c10_tr, c10_te, c10_tr.class_to_idx["automobile"]),
        "bus": (c100_tr, c100_te, c100_tr.class_to_idx["bus"]),
        "truck": (c10_tr, c10_te, c10_tr.class_to_idx["truck"]),
        "motorcycle": (c100_tr, c100_te, c100_tr.class_to_idx["motorcycle"]),
    }
    xtr, ytr, xte, yte = [], [], [], []
    for i, name in enumerate(CLASSES):
        tr, te, lab = sources[name]
        idx_tr = np.where(np.array(tr.targets) == lab)[0][:per_class_train]
        idx_te = np.where(np.array(te.targets) == lab)[0][:100]
        xtr.append(tr.data[idx_tr]); ytr += [i] * len(idx_tr)
        xte.append(te.data[idx_te]); yte += [i] * len(idx_te)
    return np.concatenate(xtr), np.array(ytr), np.concatenate(xte), np.array(yte)
