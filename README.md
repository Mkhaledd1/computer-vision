# CSE381 Computer Vision Portfolio

Ten computer-vision projects from the CSE381 Capstone & Portfolio Project Catalog,
MSA University. Each folder is a self-contained project with its own README (what it does,
results, how to run), `requirements.txt`, and demo GIF. Five are Tier 3 (advanced) projects.

| Project | Tier | What it does | Key result |
|---|---|---|---|
| [document-scanner](document-scanner) | 1 | Flattens a phone photo of a page into a clean scan | 20/20 pages, 1.26 px corner error |
| [lane-detector](lane-detector) | 1 | Classical lane detection with lane-departure warning | Both lanes in 100% of frames, 8.8 px error |
| [panorama-stitcher](panorama-stitcher) | 1 | N-photo panorama, automatic ordering, RANSAC from scratch | 6/6 photos, 87.6% inliers, 0.69 px |
| [bubble-sheet-grader](bubble-sheet-grader) | 1 | Grades photographed answer sheets, flags blank/double marks | 400/400 bubbles read correctly |
| [isp-demo](isp-demo) | 2 | Interactive camera ISP: RAW to photo, step by step (Gradio) | Demosaic 29.8 dB vs OpenCV 30.2 dB |
| [leaf-disease-classifier](leaf-disease-classifier) | 3 | Tomato leaf diseases: classical baseline vs transfer learning | 95.8% vs 83.8% |
| [arabic-ocr](arabic-ocr) | 3 | Handwritten Arabic letters and words | 98.5% letters, 96.5% characters in words |
| [vehicle-counter](vehicle-counter) | 3 | MOG2 counting + CNN classification of vehicles | 95% count accuracy |
| [crowd-density](crowd-density) | 3 | Crowd count, density heat-map, overcrowding alerts | 2.5% count error vs 5.2% baseline |
| [chest-xray-screening](chest-xray-screening) | 3 | COVID-19 vs other pneumonia X-rays, with occlusion maps | ROC AUC 0.76, patient-level split |

## Labs
My weekly lab notebooks (Labs 1–7, 9, 10) are in [labs/](labs).

## How to run any project
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/<project-folder>
pip install -r requirements.txt
```
Then follow the "How to run" section of that project's README.

## Built with
Python · OpenCV · NumPy · PyTorch · scikit-learn · Gradio, CSE381 Computer Vision, MSA University
