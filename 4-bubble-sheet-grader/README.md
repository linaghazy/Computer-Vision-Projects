# Bubble-Sheet Exam Grader

Grades a multiple-choice answer sheet from a photo: finds the page markers, flattens the sheet, reads which bubble is filled, compares with the answer key and gives a score. A sheet with a **blank** or **double-marked** answer is *flagged for manual review* instead of being graded by guessing.

**Creative part:** item analysis - a chart of how many students got each question right, so hard questions stand out.

## Result

![demo](demo.gif)

![item analysis](results/item_analysis.png)

On **simulated** sheets (fake student photos made by `main.py` with perspective, shadow and known marks; 15 students x 20 questions), bubble reading was **99.3% correct (298 of 300)**. Example sheet: score 12/20, with question 2 (blank) and question 14 (multiple marks) flagged.
**Honest reading:** these are generated sheets, not photos of real exams, so the number shows the pipeline works on clean, controlled input. I have not tested real student papers.

## How it works
1. Find the corner markers and flatten the photo (perspective). 2. Adaptive threshold. 3. Find bubble contours.
4. Measure how filled each bubble is (fill ratio); blank or several filled = flagged. 5. Compare with the key, write a score and a CSV (`results/grades.csv`).

## How to run
**Colab:** open `4_grader_demo.ipynb` (repo root) and run all cells.
**Locally** (from the repo root): `pip install -r requirements.txt`, then
`python 4-bubble-sheet-grader/main.py --demo` (simulated demo) or
`python 4-bubble-sheet-grader/main.py --sheets photos/*.jpg --key A,C,B,D,... --csv grades.csv`.

## What I learned
Flagging a blank or double-marked answer for a person is better than guessing a grade. Measuring how filled a bubble is (the fill ratio) was a steadier method than looking at colour, and good lighting-proof thresholding mattered a lot. I also learned that a high accuracy on generated sheets is not the same as working on real papers.

## Built with
Python, OpenCV, NumPy, Matplotlib. MIT License (see repo root).
