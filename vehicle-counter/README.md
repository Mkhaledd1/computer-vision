# Cairo Junction Vehicle Counter & Classifier

Counts and classifies vehicles (car, bus, truck, motorcycle) passing a fixed camera.
Moving vehicles are found with MOG2 background subtraction and morphological cleanup,
followed with a simple centroid tracker, and counted when they cross a virtual line.
Each counted vehicle is cropped and classified by a transfer-learned CNN, giving a
per-class tally, the kind of traffic survey a city would otherwise do by hand.

![demo](demo.gif)

## Result
Count accuracy: 95% (38 of 40 vehicles) · Classifier: 75.5% test accuracy (ResNet18 transfer learning) vs 57.8% (raw-pixel baseline), 4 classes

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/vehicle-counter
pip install -r requirements.txt
python train_classifier.py
python make_video.py
python main.py --video data/junction.mp4 --out output/junction_counted.mp4
```
`train_classifier.py` downloads CIFAR-10/100 (about 330 MB) the first time. `main.py` works
on any fixed-camera `.mp4` where traffic moves left to right.

## How it works
| Stage | Method |
|---|---|
| Detection | `createBackgroundSubtractorMOG2` (shadows removed), opening + closing, contours over a minimum area |
| Tracking | Nearest-centroid matching between frames; a track is dropped after 5 missed frames |
| Counting | A track is counted once when its center crosses the vertical line |
| Classification | ImageNet ResNet18 as a frozen feature extractor, logistic-regression head trained on vehicle photos |

**Classifier data:** car and truck photos from CIFAR-10, bus and motorcycle from CIFAR-100,
500 training photos per class (balanced), 100 test photos per class.

| Class | Precision | Recall |
|---|---|---|
| car | 0.78 | 0.76 |
| bus | 0.61 | 0.58 |
| truck | 0.68 | 0.72 |
| motorcycle | 0.94 | 0.96 |

Bus and truck get mixed up most, because both are big boxy vehicles in 32×32 photos.

**Test video:** `make_video.py` places CIFAR *test* photos (never seen in training) on a
three-lane road and moves them across the frame, so the true count per class is known.
Real junction footage would add occlusion and perspective, which this clip does not test.

| File | What it does |
|---|---|
| `vehicles.py` | Loads the 4 vehicle classes from CIFAR-10/100 |
| `classifier.py` | ResNet18 feature extractor + trained head |
| `train_classifier.py` | Trains the head, compares with a raw-pixel baseline |
| `counter.py` | MOG2 detection, tracking, line-crossing counter |
| `make_video.py` | Generates the junction test clip with the true counts |
| `main.py` | Runs everything on a video and prints the counts |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · PyTorch · torchvision · scikit-learn, CSE381 Computer Vision, MSA University
