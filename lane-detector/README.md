# Ring-Road Lane Detector with Lane-Departure Warning

A classical, explainable lane-marking detector for dashcam video. Every step is a
standard image-processing operation that can be checked line by line, unlike a
black-box CNN. It finds both lane lines in each frame, smooths them over time, and
warns when the car drifts too far from the lane center.

![demo](demo.gif)

## Result
Both lanes found in 100% of frames (day and night clips) · Mean lane position error: 8.8 px at 960×540

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/lane-detector
pip install -r requirements.txt
python make_video.py
python main.py --video data/road.mp4 --out output/road_lanes.mp4
```
Night clip: `python make_video.py --night --out data/night.mp4`, then run `main.py` on it.
Works on any dashcam `.mp4`; the error is only printed when a `_truth.json` file exists next to the video.

## How it works
1. Grayscale, Gaussian blur, Canny edges.
2. Trapezoid region of interest in front of the car.
3. `HoughLinesP` for line segments; almost-flat segments are dropped.
4. Segments split by slope sign and side into left and right lane.
5. One straight line fitted per side, then exponential smoothing across frames.
6. Offset = distance of the image center from the lane center, divided by lane width.
   Over 0.15 shows **LANE DEPARTURE!**

| File | What it does |
|---|---|
| `lanes.py` | ROI, Hough segments, left/right fit, smoothing, drawing |
| `main.py` | Runs the detector on a video and prints the metrics |
| `make_video.py` | Generates a highway clip (day or night) where the car weaves in its lane, with the true lane positions |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · NumPy, CSE381 Computer Vision, MSA University
