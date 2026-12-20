# Tomato Leaf-Disease Classifier

Classifies phone-style photos of tomato leaves into **healthy, early blight, late blight,
bacterial spot or leaf mold**. It first builds a classical baseline from hand-made color
and texture features (HSV histogram, LBP texture, edge density) with kNN, then a
transfer-learning model (ImageNet ResNet18, frozen, with a new linear head), and compares
the two. A small Gradio app lets anyone upload a leaf and get a diagnosis.

![demo](demo.gif)

## Result
Transfer learning: 95.8% test accuracy vs 83.8% for the classical color/texture + kNN baseline (+12.0 points) · 1,516 test photos, 5 classes

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/leaf-disease-classifier
pip install -r requirements.txt
python download_data.py
python train.py
python app.py
```
`download_data.py` fetches only the 5 tomato folders of PlantVillage (about 130 MB).
To diagnose one photo from the command line: `python predict.py path/to/leaf.jpg`.

## Per-class results (transfer learning)
| Class | Precision | Recall | Test photos |
|---|---|---|---|
| healthy | 1.000 | 0.994 | 318 |
| Early blight | 0.896 | 0.860 | 200 |
| Late blight | 0.938 | 0.950 | 382 |
| Bacterial spot | 0.979 | 0.979 | 426 |
| Leaf mold | 0.949 | 0.974 | 190 |

Early and late blight are confused most often; both make brown, ring-shaped lesions.
Confusion matrices for both models are saved to `results/` by `train.py`.

![confusion](results/confusion_transfer.png)

## Data
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (raw/color), CC BY-SA 3.0:
7,579 photos in 5 classes, 80/20 stratified split. PlantVillage photos are taken on a plain
background, so accuracy on leaves photographed in a real field will be lower. Adding a few
local leaf photos to the test set would show how big that gap is.

| File | What it does |
|---|---|
| `download_data.py` | Sparse-checkout of the 5 tomato classes |
| `features.py` | Color/texture features and the frozen ResNet18 feature extractor |
| `train.py` | Trains and compares both models, saves metrics and confusion matrices |
| `predict.py` | Diagnoses one image |
| `app.py` | Gradio web demo (works on Hugging Face Spaces) |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · PyTorch · torchvision · scikit-learn · Gradio, CSE381 Computer Vision, MSA University
