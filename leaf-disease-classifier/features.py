"""Feature extractors: hand-made color/texture features and a pretrained CNN backbone."""
import cv2
import numpy as np
import torch
from torchvision import models

CLASSES = ["healthy", "Early_blight", "Late_blight", "Bacterial_spot", "Leaf_Mold"]


def color_texture_features(bgr):
    """Classical features: HSV color histogram + LBP texture histogram + edge density."""
    img = cv2.resize(bgr, (128, 128))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    leaf = (hsv[..., 1] > 40).astype(np.uint8)  # ignore the plain background
    hist = cv2.calcHist([hsv], [0, 1, 2], leaf, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    hist /= hist.sum() + 1e-6

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    center = gray[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[1 + dy:gray.shape[0] - 1 + dy, 1 + dx:gray.shape[1] - 1 + dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    lbp_hist = np.bincount(lbp[leaf[1:-1, 1:-1] > 0].ravel(), minlength=256).astype(np.float32)
    lbp_hist /= lbp_hist.sum() + 1e-6

    edges = cv2.Canny(img, 80, 160)
    edge_density = np.array([(edges[leaf > 0] > 0).mean() if leaf.any() else 0], np.float32)
    return np.concatenate([hist, lbp_hist, edge_density])


class Backbone:
    """ImageNet-pretrained ResNet18 with the classifier removed (frozen, 512-d output)."""

    def __init__(self):
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        self.net = models.resnet18(weights=weights)
        self.net.fc = torch.nn.Identity()
        self.net.eval()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def prepare(self, bgr):
        rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        return ((rgb - self.mean) / self.std).transpose(2, 0, 1)

    @torch.no_grad()
    def __call__(self, images, batch=64):
        out = []
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.stack([self.prepare(im) for im in images[i:i + batch]]))
            out.append(self.net(x).numpy())
        return np.concatenate(out)
