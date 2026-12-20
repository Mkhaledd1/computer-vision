# Automated Bubble-Sheet Exam Grader

Grades multiple-choice answer sheets from phone photos. It finds the 4 black corner
markers, rectifies the sheet with a homography, detects the printed bubbles with contours,
measures how much of each bubble is filled, and compares the answers with the key. It
outputs a score per student, an item analysis (how many students got each question right),
and **flags blank or double-marked questions for manual review** instead of silently
mis-grading them.

![demo](demo.gif)

Green = correct answer, red = wrong answer (correct one shown in green), orange = needs review.

## Result
Bubble reading accuracy: 400/400 (100%) on 20 photographed sheets, including all 30 blank or double-marked answers correctly flagged

## How to run
```bash
git clone https://github.com/Mkhaledd1/computer-vision
cd computer-vision/bubble-sheet-grader
pip install -r requirements.txt
python make_sheets.py
python main.py --sheets sheets --key sheets/answer_key.json --out output
```
Scores are saved to `output/scores.csv` and a marked-up image of every sheet to `output/`.
Try a single included sheet: `python main.py --sheets examples --key examples/answer_key.json`.

To use it for a real quiz, print `examples/blank_template.png`, photograph the filled
sheets (all 4 corner squares visible) and name the photos `student_*.jpg`.

## How it works
1. **Markers**: adaptive threshold, contours, keep the 4 biggest solid square blobs, order them clockwise.
2. **Rectify**: `getPerspectiveTransform` from the markers to their template positions, `warpPerspective`.
3. **Bubbles**: contours with the expected radius, snapped to the 20×5 template grid.
4. **Fill ratio**: share of dark pixels inside each bubble.
5. **Decision**: top ratio ≥ 0.45 and every other < 0.30 → answer; nothing ≥ 0.30 → blank;
   two ≥ 0.30 → double mark. Blank and double marks go to the review list.
6. **Item analysis**: facility per question = share of students who answered it correctly.

## Test data
`make_sheets.py` prints the template, fills it like students would (irregular pen
scribbles, some blanks and double marks), then "photographs" it at an angle with uneven
light, blur and JPEG noise. The true answers are saved, so reading accuracy is exact.
Ten to twenty real filled sheets would be the next test.

| File | What it does |
|---|---|
| `template.py` | Sheet layout and the blank sheet drawing |
| `grader.py` | Markers, rectification, bubble detection, fill ratio, decisions |
| `make_sheets.py` | Simulated filled and photographed sheets with the true answers |
| `main.py` | Grades a folder, writes scores, item analysis and marked-up images |

## What I learned
<!-- Write two sentences in your own words about what you learned building this. -->

## Built with
Python · OpenCV · NumPy, CSE381 Computer Vision, MSA University
