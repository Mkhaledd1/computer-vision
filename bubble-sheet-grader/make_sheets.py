"""Simulate filled answer sheets photographed with a phone.

Students fill bubbles by hand: the pen marks are irregular, sometimes do not cover the whole
bubble, and a few students leave a question blank or mark two answers. The sheet is then
'photographed' at an angle with uneven light, blur and noise. True answers are saved.
"""
import argparse
import json
import os

import cv2
import numpy as np

from template import CHOICES, N_QUESTIONS, RADIUS, SHEET_H, SHEET_W, bubble_centers, draw_blank


def pen_fill(img, x, y, rng, coverage):
    """Scribble inside a bubble with many short strokes."""
    for _ in range(int(40 * coverage)):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, RADIUS - 2)
        x1, y1 = x + r * np.cos(a), y + r * np.sin(a)
        x2, y2 = x1 + rng.uniform(-10, 10), y1 + rng.uniform(-4, 4)
        cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (25, 25, 60), int(rng.integers(3, 6)))


def fill_sheet(rng, key, skill):
    sheet = draw_blank()
    centers = bubble_centers()
    truth = []
    for q in range(N_QUESTIONS):
        u = rng.random()
        if u < 0.03:
            truth.append(None)  # left blank
            continue
        ans = key[q] if rng.random() < skill else CHOICES[rng.integers(0, 5)]
        x, y = centers[(q, CHOICES.index(ans))]
        pen_fill(sheet, x, y, rng, rng.uniform(0.8, 1.2))
        if u > 0.97:  # second mark: needs manual review
            other = CHOICES[(CHOICES.index(ans) + rng.integers(1, 5)) % 5]
            pen_fill(sheet, *centers[(q, CHOICES.index(other))], rng, rng.uniform(0.8, 1.2))
            truth.append("MULTI")
        else:
            truth.append(ans)
    return sheet, truth


def photograph(sheet, rng, size=(1200, 1600)):
    W, H = size
    desk = np.full((H, W, 3), (95, 120, 140), np.uint8)
    s = rng.uniform(1.0, 1.25)
    cx, cy = W / 2 + rng.uniform(-50, 50), H / 2 + rng.uniform(-50, 50)
    rect = np.float32([[-SHEET_W / 2, -SHEET_H / 2], [SHEET_W / 2, -SHEET_H / 2],
                       [SHEET_W / 2, SHEET_H / 2], [-SHEET_W / 2, SHEET_H / 2]]) * s
    a = np.deg2rad(rng.uniform(-12, 12))
    R = np.float32([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = rect @ R.T + [cx, cy] + rng.uniform(-35, 35, (4, 2))
    if dst.min() < 20 or dst[:, 0].max() > W - 20 or dst[:, 1].max() > H - 20:
        return photograph(sheet, rng, size)  # sheet would leave the photo: take it again
    src = np.float32([[0, 0], [SHEET_W, 0], [SHEET_W, SHEET_H], [0, SHEET_H]])
    Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    warped = cv2.warpPerspective(sheet, Hm, (W, H))
    mask = cv2.warpPerspective(np.full(sheet.shape[:2], 255, np.uint8), Hm, (W, H))
    photo = np.where(mask[..., None] > 0, warped, desk)
    xx, yy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
    light = 0.95 - 0.3 * np.clip(xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1), 0, None)
    photo = cv2.GaussianBlur(photo, (3, 3), rng.uniform(0.5, 1.2))
    return (photo * light[..., None] + rng.normal(0, 5, photo.shape)).clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="sheets")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    key = [CHOICES[i] for i in rng.integers(0, 5, N_QUESTIONS)]
    truth = {"key": key, "sheets": {}}
    cv2.imwrite(os.path.join(args.out, "blank_template.png"), draw_blank())
    for i in range(args.n):
        sheet, answers = fill_sheet(rng, key, skill=rng.uniform(0.4, 0.95))
        name = f"student_{i + 1:02d}.jpg"
        cv2.imwrite(os.path.join(args.out, name), photograph(sheet, rng), [cv2.IMWRITE_JPEG_QUALITY, 85])
        truth["sheets"][name] = answers
    json.dump(truth, open(os.path.join(args.out, "truth.json"), "w"), indent=1)
    json.dump(key, open(os.path.join(args.out, "answer_key.json"), "w"))
    print(f"Wrote {args.n} photographed sheets to {args.out}/")


if __name__ == "__main__":
    main()
