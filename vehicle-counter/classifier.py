"""Transfer-learned vehicle classifier: frozen ImageNet ResNet18 + logistic-regression head."""
import cv2
import joblib
import numpy as np
import torch
from torchvision import models

from vehicles import CLASSES

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class VehicleClassifier:
    def __init__(self, head_path=None):
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        self.net = net.eval()
        self.head = joblib.load(head_path) if head_path else None

    @torch.no_grad()
    def features(self, rgb_images, size=112, batch=128):
        out = []
        for i in range(0, len(rgb_images), batch):
            x = np.stack([(cv2.resize(im, (size, size)).astype(np.float32) / 255 - MEAN) / STD
                          for im in rgb_images[i:i + batch]]).transpose(0, 3, 1, 2)
            out.append(self.net(torch.from_numpy(np.ascontiguousarray(x))).numpy())
        return np.concatenate(out)

    def predict(self, rgb_images):
        return [CLASSES[k] for k in self.head.predict(self.features(rgb_images))]
