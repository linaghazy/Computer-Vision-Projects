"""Lina's own bubble-sheet template (1000x1400, 10 questions, A-D, 4 corner markers) + a filler for testing."""
import cv2
import numpy as np

SHEET_W, SHEET_H = 1000, 1400
START_Y, ROW_SPACING, START_X, CHOICE_SPACING, BUBBLE_R = 320, 90, 300, 130, 24
N_QUESTIONS, CHOICES = 10, ["A", "B", "C", "D"]


def make_my_template():
    template = np.ones((SHEET_H, SHEET_W, 3), dtype=np.uint8) * 255
    cv2.putText(template, "Bubble Sheet Exam", (270, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    cv2.putText(template, "Name: __________________________", (120, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    m = 60                                                   # four black corner markers for homography detection
    for x, y in [(40, 40), (900, 40), (40, 1300), (900, 1300)]:
        cv2.rectangle(template, (x, y), (x + m, y + m), (0, 0, 0), -1)
    for question in range(1, N_QUESTIONS + 1):
        y = START_Y + (question - 1) * ROW_SPACING
        cv2.putText(template, str(question), (150, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        for i, choice in enumerate(CHOICES):
            x = START_X + i * CHOICE_SPACING
            cv2.circle(template, (x, y), BUBBLE_R, (0, 0, 0), 2)
            cv2.putText(template, choice, (x - 10, y - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return template


def bubble_center(q, k):
    """q, k are 0-based."""
    return START_X + k * CHOICE_SPACING, START_Y + q * ROW_SPACING


def fill_my_sheet(template, answers, rng):
    """answers[q] = list of marked choice indices ([] blank, 2+ double mark) - simulates a student with a pen."""
    img = template.copy()
    for q, marks in enumerate(answers):
        for k in marks:
            x, y = bubble_center(q, k)
            r = int(BUBBLE_R * rng.uniform(0.75, 0.95))
            cv2.circle(img, (x + int(rng.integers(-3, 4)), y + int(rng.integers(-3, 4))), r, (35, 25, 20), -1, cv2.LINE_AA)
    return img
