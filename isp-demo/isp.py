"""A small Image Signal Processor: the steps a camera runs to turn sensor data into a photo.

RAW (Bayer RGGB, 10-bit) -> black level -> demosaic -> white balance -> gamma -> 8-bit sRGB
"""
import cv2
import numpy as np

BLACK_LEVEL, WHITE_LEVEL = 64, 1023
STAGES = ["RAW (Bayer mosaic)", "Black level removed", "Demosaiced", "White balanced", "Gamma (final)"]


def subtract_black(raw):
    """Sensor values start at a small offset; remove it and scale to 0..1."""
    return np.clip((raw.astype(np.float32) - BLACK_LEVEL) / (WHITE_LEVEL - BLACK_LEVEL), 0, 1)


def bayer_masks(shape):
    """RGGB pattern: R at (even, even), G at (even, odd) and (odd, even), B at (odd, odd)."""
    r = np.zeros(shape, bool); g = np.zeros(shape, bool); b = np.zeros(shape, bool)
    r[0::2, 0::2] = True
    g[0::2, 1::2] = True
    g[1::2, 0::2] = True
    b[1::2, 1::2] = True
    return r, g, b


def demosaic_bilinear(mosaic):
    """Fill the 2 missing colors at each pixel by averaging neighbors that have them."""
    r, g, b = bayer_masks(mosaic.shape)
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    out = np.zeros(mosaic.shape + (3,), np.float32)
    for c, (mask, k) in enumerate(((r, k_rb), (g, k_g), (b, k_rb))):
        out[..., c] = cv2.filter2D(mosaic * mask, -1, k, borderType=cv2.BORDER_REFLECT)
    return out


def demosaic_opencv(mosaic):
    """OpenCV's edge-aware demosaicing, for comparison (works on 16-bit data)."""
    m16 = (mosaic * 65535).astype(np.uint16)
    # OpenCV names Bayer patterns by the 2nd row; RGGB data is BayerBG for this function
    rgb = cv2.cvtColor(m16, cv2.COLOR_BayerBG2RGB_EA)
    return rgb.astype(np.float32) / 65535


def white_balance(rgb, method="gray_world"):
    """Gray world: the average color of a scene should be gray.
    White patch: the brightest pixels should be white."""
    if method == "gray_world":
        means = rgb.reshape(-1, 3).mean(0)
    else:
        means = np.percentile(rgb.reshape(-1, 3), 99, axis=0)
    gains = means[1] / np.maximum(means, 1e-6)
    return np.clip(rgb * gains, 0, 1), gains


def gamma_srgb(linear):
    """Linear light -> sRGB (what screens expect)."""
    a = 0.055
    return np.where(linear <= 0.0031308, 12.92 * linear, (1 + a) * np.power(linear, 1 / 2.4) - a)


def run(raw, demosaic="bilinear", wb="gray_world"):
    """Returns a list of (stage name, image for display as uint8 RGB)."""
    stages = []
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
    r, g, b = bayer_masks(raw.shape)
    lin = subtract_black(raw)
    raw_vis = np.zeros(raw.shape + (3,), np.float32)
    raw_vis[..., 0][r] = raw[r] / WHITE_LEVEL
    raw_vis[..., 1][g] = raw[g] / WHITE_LEVEL
    raw_vis[..., 2][b] = raw[b] / WHITE_LEVEL
    stages.append((STAGES[0], to8(raw_vis)))
    stages.append((STAGES[1], to8(np.repeat(lin[..., None], 3, axis=2))))
    rgb = demosaic_bilinear(lin) if demosaic == "bilinear" else demosaic_opencv(lin)
    stages.append((STAGES[2], to8(rgb)))  # still linear: dark, with the color cast of the light
    rgb, gains = white_balance(rgb, wb)
    stages.append((STAGES[3], to8(rgb)))  # colors fixed, still linear (looks dark)
    stages.append((STAGES[4], to8(gamma_srgb(rgb))))
    return stages, gains


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)
