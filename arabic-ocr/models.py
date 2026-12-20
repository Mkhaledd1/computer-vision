"""Three classifiers: HOG + kNN baseline, small CNN from scratch, ResNet18 transfer learning."""
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 28


def hog_features(images):
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    return np.array([hog.compute(im).ravel() for im in images], np.float32)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * 4 * 4, 256),
                                  nn.ReLU(), nn.Dropout(0.4), nn.Linear(256, NUM_CLASSES))

    def forward(self, x):
        return self.head(self.features(x))


class ResNetTransfer(nn.Module):
    """ImageNet-pretrained ResNet18. Gray 32x32 input is upsized to 64x64 and copied to 3 channels."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = models.resnet18(weights=weights)
        self.net.fc = nn.Linear(self.net.fc.in_features, NUM_CLASSES)

    def forward(self, x):
        x = nn.functional.interpolate(x, size=64, mode="bilinear", align_corners=False)
        return self.net(x.repeat(1, 3, 1, 1))


def build(name):
    return {"cnn": SmallCNN, "resnet": ResNetTransfer}[name]()


def to_tensor(images):
    return torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)
