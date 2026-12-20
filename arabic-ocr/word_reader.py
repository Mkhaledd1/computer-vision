"""Read a line of handwritten Arabic letters: binarize, segment with connected components,
classify every letter with the trained CNN.

AHCD contains isolated letters, so the 'words' here are sequences of separate letters
(right to left), not joined cursive script.

    python word_reader.py --demo            # build test words from unseen writers and read them
"""
import argparse
import os

import cv2
import numpy as np
import torch

import data
from models import build, to_tensor


def segment(line_img):
    """Otsu binarization + connected components. Components that overlap horizontally
    (a letter and its dots) are merged. Returns boxes from right to left."""
    _, binary = cv2.threshold(line_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = [list(stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 3]
    boxes.sort(key=lambda b: b[0])
    merged = []
    for x, y, w, h in boxes:
        if merged and x <= merged[-1][0] + merged[-1][2] + 1:  # overlaps the previous group
            mx, my, mw, mh = merged[-1]
            x2, y2 = max(mx + mw, x + w), max(my + mh, y + h)
            merged[-1] = [min(mx, x), min(my, y), x2 - min(mx, x), y2 - min(my, y)]
        else:
            merged.append([x, y, w, h])
    return binary, merged[::-1]  # Arabic is read right to left


def crop_to_32(gray, box, band):
    """Cut one letter out of the grayscale line and place it in a 32x32 image like the
    training data: the whole text band (line height) is scaled to 32 px, so letter size and
    vertical position (e.g. dots above or below) are kept; the letter is centered sideways."""
    x, _, w, _ = box
    top, bottom = band
    letter = gray[top:bottom, x:x + w]
    s = 32 / letter.shape[0]
    letter = cv2.resize(letter, (max(1, min(32, int(round(w * s)))), 32), interpolation=cv2.INTER_AREA)
    out = np.zeros((32, 32), np.uint8)
    ox = (32 - letter.shape[1]) // 2
    out[:, ox:ox + letter.shape[1]] = letter
    return out


def text_band(boxes, height, min_h=32):
    """Rows that hold the text line, at least min_h tall (the size of one training letter)."""
    top = min(b[1] for b in boxes)
    bottom = max(b[1] + b[3] for b in boxes)
    if bottom - top < min_h:
        pad = min_h - (bottom - top)
        top = max(0, top - pad // 2)
        bottom = min(height, top + min_h)
    return top, bottom


def read_line(line_img, model):
    _, boxes = segment(line_img)
    if not boxes:
        return "", []
    band = text_band(boxes, line_img.shape[0])
    crops = np.stack([crop_to_32(line_img, b, band) for b in boxes])
    with torch.no_grad():
        pred = model(to_tensor(crops)).argmax(1).numpy()
    return "".join(data.LETTERS[p] for p in pred), boxes


def make_word(letters_imgs, gap=6):
    """Place 32x32 letter images right to left with a gap, on one line."""
    parts = []
    for img in letters_imgs[::-1]:  # leftmost image = last letter
        cols = np.where(img.max(0) > 40)[0]
        img = img[:, cols.min():cols.max() + 1] if len(cols) else img
        parts += [img, np.zeros((32, gap), np.uint8)]
    return cv2.copyMakeBorder(np.hstack(parts[:-1]), 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--words", type=int, default=300)
    ap.add_argument("--model", default="cnn", choices=["cnn", "resnet"])
    args = ap.parse_args()
    model = build(args.model)
    model.load_state_dict(torch.load(f"checkpoints/{args.model}.pt"))
    model.eval()
    _, _, xte, yte = data.load()
    rng = np.random.default_rng(0)
    os.makedirs("results", exist_ok=True)
    char_ok = char_total = word_ok = seg_ok = 0
    for w in range(args.words):
        idx = rng.choice(len(xte), int(rng.integers(3, 6)), replace=False)
        truth = "".join(data.LETTERS[yte[i]] for i in idx)
        line = make_word([xte[i] for i in idx])
        text, boxes = read_line(line, model)
        seg_ok += len(boxes) == len(idx)
        word_ok += text == truth
        if len(text) == len(truth):
            char_ok += sum(a == b for a, b in zip(text, truth))
        char_total += len(truth)
        if w < 6:
            vis = cv2.cvtColor(255 - line, cv2.COLOR_GRAY2BGR)
            for x, y, bw, bh in boxes:
                cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 160, 0), 1)
            cv2.imwrite(f"results/word_{w}.png", cv2.resize(vis, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
            print(f"word {w}: true {truth}  read {text}")
    print(f"\n{args.words} words from writers not seen in training:")
    print(f"  segmentation correct (right number of letters): {seg_ok / args.words:.1%}")
    print(f"  character accuracy: {char_ok / char_total:.1%}")
    print(f"  whole-word accuracy: {word_ok / args.words:.1%}")


if __name__ == "__main__":
    main()
