"""Run the ISP on every sample and compare with the reference ('phone JPEG').

    python main.py
"""
import glob
import json
import os

import cv2
import numpy as np

from isp import demosaic_bilinear, demosaic_opencv, gamma_srgb, psnr, run, subtract_black


def main():
    os.makedirs("output", exist_ok=True)
    print(f"{'image':10s} {'demosaic':10s} {'white bal.':11s} PSNR vs reference")
    scores = {}
    for path in sorted(glob.glob("samples/*_raw.png")):
        name = os.path.basename(path).replace("_raw.png", "")
        raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        ref = cv2.cvtColor(cv2.imread(f"samples/{name}_reference.jpg"), cv2.COLOR_BGR2RGB)
        for demosaic in ("bilinear", "opencv"):
            for wb in ("gray_world", "white_patch"):
                stages, _ = run(raw, demosaic, wb)
                p = psnr(stages[-1][1], ref)
                scores.setdefault((demosaic, wb), []).append(p)
                print(f"{name:10s} {demosaic:10s} {wb:11s} {p:.1f} dB")
        # demosaic quality alone: undo the color cast with the TRUE light color, so only demosaicing differs
        cast = np.float32(json.load(open("samples/casts.json"))[name])
        lin = subtract_black(raw)
        for label, fn in (("bilinear", demosaic_bilinear), ("opencv", demosaic_opencv)):
            rgb = np.clip(fn(lin) * cast.max() / cast, 0, 1)
            img = (gamma_srgb(rgb) * 255 + 0.5).astype(np.uint8)
            scores.setdefault(("demosaic only", label), []).append(psnr(img, ref))
        stages, gains = run(raw)
        strip = np.hstack([cv2.resize(img, (300, int(300 * img.shape[0] / img.shape[1]))) for _, img in stages])
        cv2.imwrite(f"output/{name}_stages.png", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    print("\nMean PSNR:")
    for k, v in scores.items():
        print(f"  {k[0]:9s} + {k[1]:11s} {np.mean(v):.1f} dB")


if __name__ == "__main__":
    main()
