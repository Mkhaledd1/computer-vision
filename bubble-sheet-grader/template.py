"""The answer-sheet layout: 20 questions x 5 choices (A-E), 4 black corner markers."""
import cv2
import numpy as np

SHEET_W, SHEET_H = 850, 1100        # sheet size in pixels after rectification (about A4 at 100 dpi)
MARKER = 40                         # corner marker size
CHOICES = "ABCDE"
N_QUESTIONS = 20
RADIUS = 14
COL_X = [(170, 4), (520, 4)]        # two columns of 10 questions: x of choice A
ROW_Y0, ROW_DY, CHOICE_DX = 260, 74, 48


def bubble_centers():
    """{(question, choice): (x, y)} in sheet coordinates."""
    out = {}
    for q in range(N_QUESTIONS):
        col, row = divmod(q, 10)
        x0 = COL_X[col][0]
        for c in range(len(CHOICES)):
            out[(q, c)] = (x0 + c * CHOICE_DX, ROW_Y0 + row * ROW_DY)
    return out


def marker_centers():
    m = MARKER / 2 + 20
    return np.float32([[m, m], [SHEET_W - m, m], [SHEET_W - m, SHEET_H - m], [m, SHEET_H - m]])


def draw_blank():
    sheet = np.full((SHEET_H, SHEET_W, 3), 255, np.uint8)
    for x, y in marker_centers():
        cv2.rectangle(sheet, (int(x - MARKER / 2), int(y - MARKER / 2)), (int(x + MARKER / 2), int(y + MARKER / 2)), (0, 0, 0), -1)
    cv2.putText(sheet, "CSE381 Quiz - Answer Sheet", (190, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(sheet, "Name: ____________________   ID: __________", (120, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    for (q, c), (x, y) in bubble_centers().items():
        if c == 0:
            cv2.putText(sheet, f"{q + 1:2d}", (x - 75, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.circle(sheet, (x, y), RADIUS, (0, 0, 0), 2)
        cv2.putText(sheet, CHOICES[c], (x - 6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
    return sheet
