"""Make RAW-like sensor images from normal photos (simulated Bayer data).

Reverses a camera: sRGB -> linear light -> add a color cast (like tungsten light, which the
white balance must remove) -> keep one color per pixel (RGGB) -> 10-bit values with a black
level and sensor noise. Saved as 16-bit PNG next to the original 'phone JPEG'.
Photos: scikit-image sample data (public domain / CC0).
"""
import json
import os

import cv2
import numpy as np
from skimage import data

from isp import BLACK_LEVEL, WHITE_LEVEL, bayer_masks

PHOTOS = {"coffee": data.coffee, "rocket": data.rocket, "chelsea": data.chelsea}


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def make(rgb8, cast, rng):
    lin = srgb_to_linear(rgb8.astype(np.float32) / 255)
    lin = lin * cast / cast.max()                     # color cast from the light source
    r, g, b = bayer_masks(lin.shape[:2])
    mosaic = lin[..., 0] * r + lin[..., 1] * g + lin[..., 2] * b
    raw = BLACK_LEVEL + mosaic * (WHITE_LEVEL - BLACK_LEVEL)
    raw += rng.normal(0, 1.5, raw.shape) + rng.poisson(np.maximum(raw * 0.02, 0)) - raw * 0.02  # read + shot noise
    return np.clip(np.round(raw), 0, WHITE_LEVEL).astype(np.uint16)


def main():
    os.makedirs("samples", exist_ok=True)
    rng = np.random.default_rng(0)
    casts = {"coffee": [1.0, 0.75, 0.45], "rocket": [0.6, 0.8, 1.0], "chelsea": [1.0, 0.85, 0.6]}
    for name, load in PHOTOS.items():
        rgb = load()
        h, w = (rgb.shape[0] // 2) * 2, (rgb.shape[1] // 2) * 2
        rgb = rgb[:h, :w]
        cv2.imwrite(f"samples/{name}_raw.png", make(rgb, np.float32(casts[name]), rng))
        cv2.imwrite(f"samples/{name}_reference.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", name)
    json.dump(casts, open("samples/casts.json", "w"))  # the true light color, for testing


if __name__ == "__main__":
    main()
