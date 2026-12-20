"""Scan one photo or a whole folder of photos.

    python main.py --input samples/doc_00.jpg --out output
    python main.py --input samples --out output --evaluate samples/corners.json
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from scanner import draw_corners, find_page_corners, order_corners, scan_look, warp_page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="an image or a folder of images")
    ap.add_argument("--out", default="output")
    ap.add_argument("--evaluate", help="corners.json with true corners, to report the error")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.input, "*.jpg"))) if os.path.isdir(args.input) else [args.input]
    truth = json.load(open(args.evaluate)) if args.evaluate else {}
    os.makedirs(args.out, exist_ok=True)

    errors, found = [], 0
    for path in paths:
        name = os.path.basename(path)
        image = cv2.imread(path)
        corners = find_page_corners(image)
        if corners is None:
            print(f"{name}: page not found")
            continue
        found += 1
        stem = os.path.splitext(name)[0]
        cv2.imwrite(os.path.join(args.out, f"{stem}_corners.jpg"), draw_corners(image, corners))
        cv2.imwrite(os.path.join(args.out, f"{stem}_scan.png"), scan_look(warp_page(image, corners)))
        if name in truth:
            true = order_corners(truth[name])
            err = np.linalg.norm(corners - true, axis=1).mean()
            errors.append(err)
            print(f"{name}: corner error {err:.1f} px")
        else:
            print(f"{name}: done")

    print(f"\nPages found: {found}/{len(paths)}")
    if errors:
        print(f"Mean corner error: {np.mean(errors):.2f} px")


if __name__ == "__main__":
    main()
