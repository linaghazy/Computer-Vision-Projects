"""Printable bubble-sheet template + a simulator that 'fills in' sheets (used for the demo and for testing).

`Layout` describes the sheet, so the same code can generate 1-column or multi-column sheets with any number of
choices. If you designed your own template, you do NOT need this file - the grader detects bubbles from the photo.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SHEET_W, SHEET_H = 800, 1100
FIRST_ROW_Y = 170
BUBBLE_R = 14
MARKER = 56          # side of the black corner squares
MARGIN = 30


@dataclass
class Layout:
    n_questions: int = 20
    n_choices: int = 4
    n_cols: int = 1
    markers: bool = True          # draw the 4 black corner squares (used to rectify the photo)

    def rows(self) -> int:
        return -(-self.n_questions // self.n_cols)

    def pitch(self) -> float:
        return 42 if self.n_cols == 1 else min(42, (SHEET_H - FIRST_ROW_Y - 110) / self.rows())

    def center(self, q: int, k: int):
        """Pixel centre of bubble `k` of question `q` (questions are numbered down each column first)."""
        c, r = divmod(q, self.rows())
        if self.n_cols == 1:
            x0, step = 330, 80
        else:
            colw = (SHEET_W - 160) / self.n_cols
            x0, step = 80 + c * colw + 110, min(70, (colw - 130) / self.n_choices)
        return int(x0 + k * step), int(FIRST_ROW_Y + r * self.pitch())

    def number_x(self, q: int) -> int:
        return self.center(q, 0)[0] - (130 if self.n_cols == 1 else 100)


def make_template(n_questions=20, title="CSE381 Quiz - Answer Sheet", layout: Layout | None = None) -> np.ndarray:
    """White sheet, optional 4 black corner markers, numbered rows of empty bubbles. Print this on A4."""
    L = layout or Layout(n_questions=n_questions)
    img = np.full((SHEET_H, SHEET_W, 3), 255, np.uint8)
    if L.markers:
        for x, y in [(MARGIN, MARGIN), (SHEET_W - MARGIN - MARKER, MARGIN),
                     (SHEET_W - MARGIN - MARKER, SHEET_H - MARGIN - MARKER), (MARGIN, SHEET_H - MARGIN - MARKER)]:
            cv2.rectangle(img, (x, y), (x + MARKER, y + MARKER), (0, 0, 0), -1)
    cv2.putText(img, title, (130, 110), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    for q in range(L.n_questions):
        cx0, cy0 = L.center(q, 0)
        cv2.putText(img, f"{q+1:2d}.", (L.number_x(q), cy0 + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        for k in range(L.n_choices):
            x, y = L.center(q, k)
            cv2.circle(img, (x, y), BUBBLE_R, (0, 0, 0), 2, cv2.LINE_AA)
            if q < L.rows():           # choice letters above the first row of each column
                cv2.putText(img, "ABCDEFGH"[k], (x - 6, y - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def fill_sheet(template, answers, rng=None, layout: Layout | None = None):
    """Simulate a student: `answers[q]` is a list of marked choice indices ([] = blank, 2+ = double mark)."""
    rng = rng or np.random.default_rng(0)
    L = layout or Layout(n_questions=len(answers))
    img = template.copy()
    for q, marks in enumerate(answers):
        for k in marks:
            r = int(BUBBLE_R * rng.uniform(0.75, 0.95))                       # imperfect pen fill
            x, y = L.center(q, k)
            cv2.circle(img, (x + int(rng.integers(-2, 3)), y + int(rng.integers(-2, 3))), r, (35, 25, 20), -1, cv2.LINE_AA)
    return img
