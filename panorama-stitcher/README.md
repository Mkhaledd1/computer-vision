# Panorama Stitcher (N images, automatic ordering)

Stitches a series of overlapping photos into one wide panorama. The photos can be given
in any order: the program matches every pair, works out which photos overlap, picks the
best-connected photo as the center and chains the others to it. Matching uses SIFT and
Lowe's ratio test; the homography is estimated with **RANSAC and DLT written from scratch**
(no `cv2.findHomography`); photos are projected onto a cylinder, inverse-warped and joined
with feather blending.

![demo](demo.gif)

## Result
Boat series: 6/6 photos stitched from a shuffled order · RANSAC inliers 3,034/3,465 (87.6%) · mean reprojection error 0.69 px · panorama 2577×749 px

![panorama](panorama_boat.jpg)

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/panorama-stitcher
pip install -r requirements.txt
python stitch.py --images photos/boat --out output/boat.jpg --shuffle
```
Flat scene (a folded paper map photographed in 6 parts):
`python stitch.py --images photos/budapest --out output/budapest.jpg --focal 0`
(6/6 photos, 87.3% inliers, 1.06 px reprojection error).

Your own photos: put 3+ photos with about 40% overlap in a folder and pass it with `--images`.
Use the default cylinder projection when you turn on the spot, and `--focal 0` for a flat
surface such as a wall or a document.

## How it works
1. **Cylinder projection** (optional): bends each photo so a turning camera does not stretch the edges.
2. **SIFT** keypoints and descriptors in every photo.
3. **Ratio test** (0.75): keep a match only if it is clearly better than the second-best one.
4. **RANSAC**: 2,000 times, fit a homography to 4 random matches with the normalized DLT
   (SVD); keep the one with most matches under 3 px, then refit on all its inliers.
5. **Automatic ordering**: pairs with 40+ inliers are linked; the photo with the most inliers
   in total becomes the center, and the others are chained to it along the strongest links.
6. **Inverse warping** onto the center photo's plane and **feather blending**, where each
   photo's weight grows with its distance from its own border, so seams fade out.

| File | What it does |
|---|---|
| `homography.py` | SIFT, ratio test, normalized DLT, RANSAC |
| `stitch.py` | Cylinder projection, ordering, warping, blending, command line |
| `photos/` | Two test series from OpenCV's `opencv_extra` test data (resized) |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · NumPy, CSE381 Computer Vision, MSA University
