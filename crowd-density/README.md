# Hajj/Umrah Crowd Density Estimator

Estimates how many people are in an overhead camera view, where they are packed most
tightly, and how fast the crowd is growing. Heads are found with a Laplacian-of-Gaussian
spot detector, turned into a per-area density heat-map, and each frame is labeled
**safe / caution / overcrowded**. A second alert fires when the count rises quickly,
because the rate of build-up is the more useful early safety signal.

![demo](demo.gif)

## Result
LoG head detection: mean absolute error 7.0 people (2.5%) vs 14.6 people (5.2%) for the edge-density baseline · mean crowd 279, peak 420

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/crowd-density
pip install -r requirements.txt
python simulate.py --seed 1 --out data/calib.mp4
python simulate.py --seed 7 --out data/plaza.mp4
python calibrate.py --video data/calib.mp4
python main.py --video data/plaza.mp4 --out output/plaza_density.mp4
```
Calibration and testing use **different** clips (different seeds, crowd center and people),
so the reported error is not measured on the data used for tuning.

## How it works
| Step | Method |
|---|---|
| Classical baseline | Fraction of Canny edge pixels, mapped to a count by a line fitted on the calibration clip |
| Head detection | Gaussian blur (σ = 4) + Laplacian; local maxima above a calibrated threshold = heads |
| Density map | People per 60×60 px cell, lightly smoothed, shown as a heat-map |
| Level | Busiest cell: < 4 safe, 4–5 caution, ≥ 6 overcrowded |
| Rate alert | Change in count over the last 2 s; above +2 people/s shows **FAST BUILD-UP** |

## Data
Public crowd datasets (ShanghaiTech and similar) are shared through Google Drive or Kaggle
links. This repo includes an overhead-crowd simulator instead (`simulate.py`): people are
drawn as a dark head on colored shoulders, a crowd forms around a random "stage", peaks,
then thins out, and the true count is known for every frame. The detector works on any
overhead video; for real footage, calibrate on a few hand-counted frames first.

Known limits: real crowds have occlusion, perspective and light-colored head coverings,
which make head spots harder to see than in the simulation.

| File | What it does |
|---|---|
| `density.py` | Edge baseline, LoG head detector, density map, safety level, heat overlay |
| `calibrate.py` | Fits the baseline and picks the detector threshold on a labeled clip |
| `simulate.py` | Generates overhead crowd clips with the true counts |
| `main.py` | Runs on a video, draws the heat-map and alerts, prints the errors |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · NumPy, CSE381 Computer Vision, MSA University
