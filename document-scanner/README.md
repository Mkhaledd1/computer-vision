# Automatic Document Scanner

Turns a phone photo of a page taken at an angle into a flat, clean "scanned" image,
the same problem apps like CamScanner solve. It finds the page outline with Canny edges
and contours (with an Otsu brightness fallback), estimates a homography from the 4
corners, warps the page to a top-down view, and applies an adaptive threshold so the
result looks like a real scan.

![demo](demo.gif)

## Result
Pages found: 20/20 · Mean corner error: 1.26 px (on 20 generated test photos with known corners)

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/document-scanner
pip install -r requirements.txt
python make_samples.py
python main.py --input samples --out output --evaluate samples/corners.json
```
To scan one photo (an example is included): `python main.py --input examples/photo.jpg --out output`

## How it works
1. Grayscale, Gaussian blur, Canny edges, morphological closing.
2. Largest contour, convex hull, `approxPolyDP` to get 4 corners (Otsu mask if edges fail).
3. Corners ordered TL, TR, BR, BL and mapped to a rectangle with `getPerspectiveTransform`.
4. `warpPerspective` for the top-down page, then `adaptiveThreshold` for the scan look.

| File | What it does |
|---|---|
| `scanner.py` | Corner detection, warping and the scan effect |
| `main.py` | Command line: scan one image or a folder, optional accuracy report |
| `make_samples.py` | Generates test photos (page at a random angle, uneven light, noise) with the true corners |

The test photos are generated so accuracy can be measured exactly. Replace them with
your own photos to see how it handles real lighting.

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · NumPy, CSE381 Computer Vision, MSA University
