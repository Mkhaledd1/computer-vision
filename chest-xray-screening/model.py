"""Frozen ImageNet DenseNet121 features + logistic-regression head, and an occlusion map."""
import cv2
import numpy as np
import torch
from torchvision import models

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prepare(gray, size=224):
    """Histogram-equalize (CLAHE), resize, 3 channels, ImageNet normalization."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = cv2.resize(clahe.apply(gray), (size, size)).astype(np.float32) / 255
    img = (np.repeat(img[..., None], 3, axis=2) - MEAN) / STD
    return img.transpose(2, 0, 1)


class Backbone:
    def __init__(self):
        net = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        net.classifier = torch.nn.Identity()
        self.net = net.eval()

    @torch.no_grad()
    def __call__(self, batch):
        return self.net(torch.from_numpy(np.ascontiguousarray(batch))).numpy()

    def embed_images(self, grays, batch=32):
        out = []
        for i in range(0, len(grays), batch):
            out.append(self(np.stack([prepare(g) for g in grays[i:i + batch]])))
        return np.concatenate(out)


def occlusion_map(gray, backbone, head, patch=32, stride=16):
    """How much the COVID-19 probability drops when each patch is hidden (gray box)."""
    x = prepare(gray)
    base = head.predict_proba(backbone(x[None]))[0, 1]
    size = x.shape[1]
    positions = [(r, c) for r in range(0, size - patch + 1, stride) for c in range(0, size - patch + 1, stride)]
    batch = np.repeat(x[None], len(positions), axis=0)
    for k, (r, c) in enumerate(positions):
        batch[k, :, r:r + patch, c:c + patch] = 0
    probs = []
    for i in range(0, len(batch), 64):
        probs.append(head.predict_proba(backbone(batch[i:i + 64]))[:, 1])
    probs = np.concatenate(probs)
    heat = np.zeros((size, size), np.float32)
    count = np.zeros((size, size), np.float32)
    for (r, c), p in zip(positions, probs):
        heat[r:r + patch, c:c + patch] += base - p
        count[r:r + patch, c:c + patch] += 1
    return base, heat / np.maximum(count, 1)


def overlay(gray, heat):
    img = cv2.cvtColor(cv2.resize(gray, (224, 224)), cv2.COLOR_GRAY2BGR)
    h = np.clip(heat / (np.abs(heat).max() + 1e-6), 0, 1)
    color = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.6, color, 0.4, 0)
