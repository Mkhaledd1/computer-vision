# Chest X-Ray Screening Classifier (COVID-19 vs other pneumonia)

Classifies frontal chest X-rays of pneumonia patients as **COVID-19** or **other pneumonia**
(bacterial, other viral, fungal). It uses transfer learning: an ImageNet DenseNet121 as a
frozen feature extractor with a new class-balanced logistic-regression head. Because medical
data is small and imbalanced, results are reported with precision/recall, ROC AUC and a
patient-level split, plus occlusion maps that show which parts of the image drove each
prediction.

> Student project for learning. It is not a medical device and must not be used for diagnosis.

![demo](demo.gif)

## Result
ROC AUC 0.76 · balanced accuracy 71.4% · COVID-19 sensitivity 78.3%, precision 84.9% · 160 test X-rays from 103 patients never seen in training

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/chest-xray-screening
pip install -r requirements.txt
python download_data.py
python train.py
```
`download_data.py` clones the dataset (about 1.1 GB). `train.py` writes `results/results.json`,
`results/confusion.png` and `results/occlusion_maps.png`.

## Results in detail
| Metric | Value |
|---|---|
| Accuracy | 74.4% (majority-class baseline: 71.9%) |
| Balanced accuracy | 71.4% |
| ROC AUC | 0.764 |
| COVID-19 sensitivity / precision | 78.3% / 84.9% |
| Other pneumonia specificity | 64.4% |
| Confusion [[TN, FP], [FN, TP]] | [[29, 16], [25, 90]] |

**By X-ray view** (stretch goal: results split by a second variable)

| View | Test images | Accuracy | ROC AUC |
|---|---|---|---|
| AP (often bedside, sicker patients) | 73 | 87.7% | 0.894 |
| PA (standing) | 87 | 63.2% | 0.641 |

The gap between views is a warning sign. The occlusion maps show that the model often looks
at image borders, text labels and markers instead of the lungs. In this collection COVID-19
images come from different hospitals and papers than the other pneumonia images, so the
model can partly learn *where an image came from*. That is a known problem with this kind of
dataset, and the occlusion maps are how it was found here.

## How it works
1. Select frontal X-rays (PA/AP) with a pneumonia finding; label COVID-19 = 1, other = 0.
2. Split **by patient** (25% of patients for testing), so no patient is in both sets.
3. CLAHE contrast, resize to 224×224, ImageNet DenseNet121 features (1,024 numbers per image).
4. Standardize, logistic regression with `class_weight="balanced"` (COVID-19 images outnumber
   the others about 2.5 to 1); C picked by 5-fold patient-grouped cross-validation on the training set.
5. Occlusion maps: hide one 32×32 patch at a time and record how much the COVID-19
   probability drops.

## Data
[COVID-19 Image Data Collection](https://github.com/ieee8023/covid-chestxray-dataset)
(Cohen et al., arXiv:2006.11988): 669 frontal X-rays from 409 patients were used. Each
image has its own license, listed in the dataset's `metadata.csv`. The images are not
included in this repository.

| File | What it does |
|---|---|
| `download_data.py` | Clones the dataset |
| `dataset.py` | Selects images and builds labels |
| `model.py` | Preprocessing, DenseNet121 features, occlusion map |
| `train.py` | Patient-level split, training, metrics, plots |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · PyTorch · torchvision · scikit-learn · OpenCV · pandas, CSE381 Computer Vision, MSA University
