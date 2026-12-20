"""Grade a folder of photographed answer sheets.

    python main.py --sheets sheets --key sheets/answer_key.json --out output
Prints per-student scores, item analysis, and sheets that need manual review.
"""
import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

from grader import detect_bubbles, draw, fill_ratios, grade, read_answers, rectify
from template import N_QUESTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--key", required=True, help="JSON list of correct answers, e.g. [\"A\", \"C\", ...]")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    key = json.load(open(args.key))
    truth_path = os.path.join(args.sheets, "truth.json")
    truth = json.load(open(truth_path))["sheets"] if os.path.exists(truth_path) else None
    os.makedirs(args.out, exist_ok=True)

    rows, correct_per_q, n_graded, read_ok, read_total = [], np.zeros(N_QUESTIONS), 0, 0, 0
    for path in sorted(glob.glob(os.path.join(args.sheets, "student_*.jpg"))):
        name = os.path.basename(path)
        sheet = rectify(cv2.imread(path))
        if sheet is None:
            print(f"{name}: corner markers not found -> manual review")
            rows.append([name, "", "markers not found"])
            continue
        centers, binary = detect_bubbles(sheet)
        answers = read_answers(fill_ratios(binary, centers))
        score = grade(answers, key)
        review = [f"Q{q + 1}" for q, a in enumerate(answers) if a in (None, "MULTI", "UNSURE")]
        rows.append([name, score, " ".join(review)])
        n_graded += 1
        correct_per_q += [a == k for a, k in zip(answers, key)]
        cv2.imwrite(os.path.join(args.out, name.replace(".jpg", "_graded.png")), draw(sheet, centers, answers, key))
        if truth:
            t = [x if x in ("MULTI", None) else x for x in truth[name]]
            ok = [a == b or (a == "UNSURE" and b == "MULTI") for a, b in zip(answers, t)]
            read_ok += sum(ok)
            read_total += len(ok)
        print(f"{name}: {score}/{N_QUESTIONS}" + (f"   review: {', '.join(review)}" if review else ""))

    with open(os.path.join(args.out, "scores.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["sheet", "score", "needs review"]] + rows)
    print("\nItem analysis (facility = share of students who got it right):")
    facility = correct_per_q / max(n_graded, 1)
    for q in np.argsort(facility)[:5]:
        print(f"  Q{q + 1}: facility {facility[q]:.0%}  (hardest)")
    if truth:
        print(f"\nBubble reading accuracy: {read_ok}/{read_total} ({read_ok / read_total:.1%}) "
              f"· sheets graded: {n_graded}/{len(rows)}")


if __name__ == "__main__":
    main()
