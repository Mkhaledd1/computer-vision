# Arabic Handwritten Character & Word Reader

Recognizes handwritten Arabic letters (alef to yeh, 28 classes) and reads short lines of
letters. Three classifiers are compared on writers the models never saw: a classical
HOG + kNN baseline, a CNN trained from scratch, and an ImageNet ResNet18 fine-tuned with
transfer learning. A word reader then segments a line into letters with connected
components (keeping each letter's dots with it) and classifies them right to left.

![demo](demo.gif)

## Result
CNN: 98.5% test accuracy vs 79.6% for HOG + kNN (3,360 letters from unseen writers) · word reader: 96.5% character accuracy, 91.3% of words fully correct

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/arabic-ocr
pip install -r requirements.txt
python download_data.py
python train.py
python word_reader.py --demo
```
Training all three models takes about 25 minutes on a 4-core CPU.
Note: the HOG baseline needs `opencv-contrib-python` (in OpenCV 5, `HOGDescriptor` moved to the contrib modules).
Train one model only: `python train.py --only cnn`.

## Results
| Model | Test accuracy |
|---|---|
| HOG + kNN (classical baseline) | 79.58% |
| CNN from scratch (3 conv blocks, BatchNorm, dropout) | **98.51%** |
| ResNet18 transfer learning (ImageNet, fine-tuned, 6 epochs) | 98.39% |
| Original AHCD paper (El-Sawy, Loey et al., 2017) | 94.9% |

Hardest letters for the CNN: *thal* (95.0%), then *zain*, *zah* and *qaf* (95.8% each).
Each has a twin that differs only by a dot or a small stroke (dal/thal, reh/zain, tah/zah, feh/qaf).

With 32×32 grayscale letters, a small CNN trained from scratch does as well as a big
pretrained network: ImageNet features help most when the images look like photos and the
dataset is small, and neither is true here.

**Word reader** (300 lines of 3–5 letters built from test letters):

| Step | Result |
|---|---|
| Segmentation (right number of letters found) | 98.3% |
| Character accuracy | 96.5% |
| Whole-word accuracy | 91.3% |

## How it works
1. **Data**: letters stored column-major in CSV, transposed back to 32×32 images.
2. **Training**: random small rotations and shifts as augmentation, AdamW, one-cycle learning rate, label smoothing.
3. **Segmentation**: Otsu binarization, `connectedComponentsWithStats`, components that
   overlap horizontally (a letter and its dots) are merged, boxes sorted right to left.
4. **Classification**: each letter is cut from the gray line, scaled so the line height is
   32 px (keeping dot positions), centered and passed to the CNN.

AHCD has **isolated letters only**, so the lines are separate letters, not joined cursive
writing. Real Arabic words connect most letters, which needs a different segmentation step.

## Data
[Arabic Handwritten Characters Dataset (AHCD)](https://github.com/mloey/Arabic-Handwritten-Characters-Dataset),
16,800 letters by 60 writers, ODbL license. Training and test writers are different people.

| File | What it does |
|---|---|
| `download_data.py` | Clones AHCD and extracts the CSV files |
| `data.py` | Loads the letters and their names |
| `models.py` | HOG features, small CNN, ResNet18 transfer model |
| `train.py` | Trains and compares the three models |
| `word_reader.py` | Segmentation + recognition of a line of letters |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · PyTorch · torchvision · OpenCV · scikit-learn, CSE381 Computer Vision, MSA University
