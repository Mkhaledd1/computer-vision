"""Load AHCD from the CSV files as numpy arrays."""
import glob

import numpy as np

# Class 1..28 in the dataset order (alef ... yeh)
LETTERS = ["ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص",
           "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"]
NAMES = ["alef", "beh", "teh", "theh", "jeem", "hah", "khah", "dal", "thal", "reh", "zain",
         "seen", "sheen", "sad", "dad", "tah", "zah", "ain", "ghain", "feh", "qaf", "kaf",
         "lam", "meem", "noon", "heh", "waw", "yeh"]


def _read(pattern):
    return np.loadtxt(glob.glob(pattern)[0], delimiter=",", dtype=np.float32)


def load(root="data/csv"):
    """Returns x_train, y_train, x_test, y_test. Images are 32x32 uint8, white ink on black.

    The CSV stores each image column-major, so it is transposed back here.
    Labels are 0..27.
    """
    out = []
    for split in ("Train", "Test"):
        x = _read(f"{root}/csv{split}Images*.csv").reshape(-1, 32, 32).transpose(0, 2, 1)
        y = _read(f"{root}/csv{split}Label*.csv").astype(np.int64).ravel() - 1
        out += [x.astype(np.uint8), y]
    return tuple(out)
