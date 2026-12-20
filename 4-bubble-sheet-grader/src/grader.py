"""Bubble-sheet grader that works with ANY template of circular bubbles.

1. Rectify the photo: use the 4 black corner squares if the sheet has them, otherwise the outline of the page.
2. Find every bubble by contour (self-calibrating: the typical bubble size is measured, not hard-coded).
3. Group bubbles into rows, split rows into questions of `n_choices`, number them down each column.
4. Fill ratio per bubble -> marked / blank / multiple.  5. Grade, flag ambiguous answers, item analysis.
6. Creative extra: `annotate_graded` draws a teacher's red-pen marking back onto the ORIGINAL photo.
"""
from __future__ import annotations

import csv

import cv2
import numpy as np

from common.utils import find_largest_quad, four_point_transform, order_corners

FILLED_T = 0.45          # fill ratio above this counts as 'marked'
GREEN, RED, YELLOW = (60, 170, 40), (40, 40, 220), (0, 190, 255)


# ------------------------------------------------------------------ rectification
def find_markers(img):
    """The 4 big black squares at the sheet corners -> their centres, or None if the sheet has no markers."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # RETR_LIST (not EXTERNAL): the markers are islands inside the sheet, which may itself sit on a dark table
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    img_area = img.shape[0] * img.shape[1]
    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        x, y, w, h = cv2.boundingRect(c)
        if not (0.0008 * img_area < a < 0.03 * img_area) or not (0.7 < w / h < 1.4) or a / (w * h) < 0.7:
            continue
        cands.append((a, c))
    cands = sorted(cands, key=lambda t: -t[0])[:4]
    if len(cands) < 4:
        return None
    centres = np.array([cv2.minAreaRect(c)[0] for _, c in cands], np.float32)
    # the 4 markers must be spread out like corners, not 4 random blobs
    if (centres.max(0) - centres.min(0)).min() < 0.4 * min(img.shape[:2]):
        return None
    return order_corners(centres)


def page_quad(img):
    """Fallback for templates without markers: the bright page on a darker surface."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return find_largest_quad(bw, min_area_frac=0.25)


def rectify_with_H(img):
    pts, mode = find_markers(img), "markers"
    if pts is None:
        pts, mode = page_quad(img), "page outline"
    if pts is None:
        raise RuntimeError("Could not find the sheet: need 4 black corner squares or a page on a darker background.")
    warped, H = four_point_transform(img, pts)
    return warped, H, mode


def rectify(img):
    return rectify_with_H(img)[0]


# ------------------------------------------------------------------ bubble detection
def find_circles(sheet, min_frac=0.0003, max_frac=0.004):
    """Detect bubbles by contour. Self-calibrating: keeps blobs close to the median bubble size."""
    gray = cv2.cvtColor(sheet, cv2.COLOR_BGR2GRAY)
    block = max(31, (min(sheet.shape[:2]) // 25) | 1)
    bw = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, block, 10)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_img = sheet.shape[0] * sheet.shape[1]
    cand = []
    for c in cnts:
        a = cv2.contourArea(c)
        if not (min_frac * area_img < a < max_frac * area_img):
            continue
        x, y, w, h = cv2.boundingRect(c)
        per = cv2.arcLength(c, True)
        if not (0.75 < w / h < 1.3) or 4 * np.pi * a / (per * per + 1e-6) < 0.6:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        cand.append((cx, cy, r, a))
    if not cand:
        return [], gray
    med = np.median([c[3] for c in cand])
    return [c[:3] for c in cand if 0.55 * med < c[3] < 1.8 * med], gray


def layout_questions(circles, n_choices=4):
    """Group bubbles into rows (same y), cut each row into questions of `n_choices`, number down each column."""
    if not circles:
        return []
    med_r = float(np.median([c[2] for c in circles]))
    circles = sorted(circles, key=lambda b: b[1])
    rows, cur = [], []
    for b in circles:
        if cur and abs(b[1] - np.mean([t[1] for t in cur])) > 0.7 * med_r:
            rows.append(cur)
            cur = []
        cur.append(b)
    rows.append(cur)
    columns = {}
    for row in rows:
        row = sorted(row, key=lambda b: b[0])
        n_chunks = -(-len(row) // n_choices)
        for j in range(n_chunks):
            chunk = row[j * n_choices:(j + 1) * n_choices]
            columns.setdefault(j, []).append((np.mean([b[1] for b in chunk]), chunk if len(chunk) == n_choices else None,
                                              chunk))
    questions = []
    for j in sorted(columns):
        for _, ok_chunk, raw_chunk in sorted(columns[j], key=lambda t: t[0]):
            questions.append(ok_chunk if ok_chunk is not None else raw_chunk)
    return questions


def fill_ratio(gray, cx, cy, r):
    m = np.zeros_like(gray)
    cv2.circle(m, (int(cx), int(cy)), max(int(r * 0.7), 3), 255, -1)
    return float(np.mean(gray[m > 0] < 140))


# ------------------------------------------------------------------ reading + grading
def read_sheet_full(img, n_choices=4, filled_t=FILLED_T):
    """Everything about one photographed sheet: per-question marks/status/bubble positions + the rectified sheet."""
    sheet, H, mode = rectify_with_H(img)
    circles, gray = find_circles(sheet)
    reads = []
    for chunk in layout_questions(circles, n_choices):
        if len(chunk) != n_choices:
            reads.append({"marks": [], "status": "unreadable", "ratios": [], "bubbles": chunk})
            continue
        ratios = [fill_ratio(gray, *b) for b in chunk]
        marks = [i for i, r in enumerate(ratios) if r > filled_t]
        status = "ok" if len(marks) == 1 else ("blank" if not marks else "multiple")
        reads.append({"marks": marks, "status": status, "ratios": ratios, "bubbles": chunk})
    return {"reads": reads, "sheet": sheet, "H": H, "mode": mode}


def read_sheet(img, n_choices=4):
    res = read_sheet_full(img, n_choices)
    return res["reads"], res["sheet"]


def grade(reads, key):
    """Score one student. Ambiguous/blank answers are FLAGGED for manual review (not silently marked wrong)."""
    score, flagged = 0, []
    for q, (rd, k) in enumerate(zip(reads, key)):
        if rd["status"] == "ok":
            score += rd["marks"][0] == k
        else:
            flagged.append((q + 1, rd["status"]))
    return score, flagged


def item_analysis(all_reads, key):
    """Facility per question = fraction of students answering correctly (low value = hard question)."""
    fac = []
    for q, k in enumerate(key):
        right = [r[q]["status"] == "ok" and r[q]["marks"][0] == k for r in all_reads if q < len(r)]
        fac.append(float(np.mean(right)))
    return fac


# ------------------------------------------------------------------ creative extras
def annotate_graded(res, key, photo=None):
    """Teacher's red pen: green ring = correct, red ring + cross = wrong (with the right answer outlined in green),
    yellow box = blank / double mark needing manual review, big score stamped on the page.

    Returns (annotated_rectified_sheet, annotated_original_photo or None). The marks are drawn on the rectified
    sheet and warped BACK onto the original photo with the inverse homography.
    """
    reads, sheet, H = res["reads"], res["sheet"], res["H"]
    layer = np.zeros_like(sheet)
    cover = np.zeros(sheet.shape[:2], np.uint8)          # where the pen touched the page (alpha mask)
    score, _ = grade(reads, key)
    t = max(2, sheet.shape[1] // 260)                      # line thickness scales with the image

    def draw(fn, *a, **kw):
        fn(layer, *a, **kw)
        fn(cover, *a, **{**kw, "color": 255})

    for q, rd in enumerate(reads):
        if q >= len(key) or not rd["bubbles"] or len(rd["bubbles"]) != len(reads[0]["bubbles"]):
            continue
        b = rd["bubbles"]
        k = key[q]
        if rd["status"] == "ok":
            m = rd["marks"][0]
            x, y, r = b[m]
            if m == k:
                draw(cv2.circle, (int(x), int(y)), int(r * 1.5), color=GREEN, thickness=t, lineType=cv2.LINE_AA)
            else:
                draw(cv2.circle, (int(x), int(y)), int(r * 1.5), color=RED, thickness=t, lineType=cv2.LINE_AA)
                d = int(r * 0.9)
                for p, s in (((x - d, y - d), (x + d, y + d)), ((x - d, y + d), (x + d, y - d))):
                    draw(cv2.line, (int(p[0]), int(p[1])), (int(s[0]), int(s[1])), color=RED, thickness=t, lineType=cv2.LINE_AA)
                kx, ky, kr = b[k]
                draw(cv2.circle, (int(kx), int(ky)), int(kr * 1.5), color=GREEN, thickness=max(1, t - 1), lineType=cv2.LINE_AA)
        else:
            xs, ys = [c[0] for c in b], [c[1] for c in b]
            r = b[0][2]
            draw(cv2.rectangle, (int(min(xs) - r * 1.6), int(min(ys) - r * 1.5)), (int(max(xs) + r * 1.6), int(max(ys) + r * 1.5)),
                 color=YELLOW, thickness=t, lineType=cv2.LINE_AA)
    h, w = sheet.shape[:2]
    scale = w / 800 * 1.9
    text = f"{score}/{len(key)}"
    pos = (int(w * 0.40), int(h * 0.945))
    draw(cv2.putText, text, pos, cv2.FONT_HERSHEY_SCRIPT_COMPLEX, scale, color=RED, thickness=max(2, t), lineType=cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SCRIPT_COMPLEX, scale, max(2, t))
    draw(cv2.ellipse, (pos[0] + tw // 2, pos[1] - th // 2), (int(tw * 0.75), int(th * 1.3)), -4, 0, 360,
         color=RED, thickness=max(2, t), lineType=cv2.LINE_AA)

    out_sheet = sheet.copy()
    out_sheet[cover > 0] = layer[cover > 0]
    out_photo = None
    if photo is not None:
        Hinv = np.linalg.inv(H)
        size = (photo.shape[1], photo.shape[0])
        layer_w = cv2.warpPerspective(layer, Hinv, size)
        alpha = cv2.warpPerspective(cover, Hinv, size).astype(np.float32)[..., None] / 255.0
        # layer_w is blended with black where the pen did not touch, so divide the alpha back out at soft edges
        pen = layer_w.astype(np.float32) / np.maximum(alpha, 1e-3)
        out_photo = np.clip(photo * (1 - alpha) + np.clip(pen, 0, 255) * alpha, 0, 255).astype(np.uint8)
    return out_sheet, out_photo


def answers_string(reads, n_questions=None):
    """e.g. 'ACB?D' - '?' where the answer was blank / double marked / unreadable."""
    letters = "ABCDEFGH"
    return "".join(letters[r["marks"][0]] if r["status"] == "ok" else "?" for r in reads[:n_questions])


def export_csv(rows, path, key):
    """rows: list of (name, reads). Writes one line per student: score, percent, answers string, flagged questions."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet", "score", "out_of", "percent", "answers", "flagged_for_review"])
        for name, reads in rows:
            s, fl = grade(reads, key)
            w.writerow([name, s, len(key), round(100 * s / len(key), 1), answers_string(reads, len(key)),
                        " ".join(f"Q{q}({st})" for q, st in fl)])
