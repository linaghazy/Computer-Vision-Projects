"""Bubble-sheet grader CLI.

  python 05-bubble-sheet-grader/main.py --demo
  python 05-bubble-sheet-grader/main.py --make-template sheet.png
  python 05-bubble-sheet-grader/main.py --sheets photos/*.jpg --key A,C,B,D,... [--choices 4] [--csv results.csv] [--out-dir graded/]
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import synth  # noqa: E402
from common.utils import label, load_image, save_gif, save_image  # noqa: E402
from grader import (annotate_graded, export_csv, grade, item_analysis, read_sheet_full)  # noqa: E402
from my_template import N_QUESTIONS as MY_NQ, fill_my_sheet, make_my_template  # noqa: E402
from sheet import Layout, fill_sheet, make_template  # noqa: E402


def simulate_students(n=15, seed=0, layout=None):
    """Fake photographed sheets (with perspective, shadow, background) + the true marks, for demo and tests."""
    L = layout or Layout()
    rng = np.random.default_rng(seed)
    key = rng.integers(0, L.n_choices, L.n_questions)
    difficulty = rng.uniform(0.35, 0.95, L.n_questions)         # probability a student answers correctly
    template = make_template(layout=L)
    students = []
    for s in range(n):
        ans = []
        for q in range(L.n_questions):
            if rng.random() < difficulty[q]:
                ans.append([int(key[q])])
            else:
                ans.append([int(rng.choice([c for c in range(L.n_choices) if c != key[q]]))])
        if s % 4 == 0:                                   # a few ambiguous sheets: double mark + a blank
            q1, q2 = rng.choice(L.n_questions, 2, replace=False)
            ans[q1] = ans[q1] + [int((ans[q1][0] + 1) % L.n_choices)]
            ans[q2] = []
        sheet = fill_sheet(template, ans, rng, L)
        quad = np.float32([[70, 60], [830, 50], [850, 1140], [50, 1150]]) + rng.uniform(-28, 28, (4, 2)).astype(np.float32)
        photo, _ = synth.perspective_photo(sheet, (900, 1200), quad, seed=s)
        students.append((photo, ans))
    return key, students


def evaluate(key, students, n_choices, layout_q):
    reads_all, correct_reads, total_q, score_ok = [], 0, 0, 0
    first = None
    for i, (photo, ans) in enumerate(students):
        res = read_sheet_full(photo, n_choices)
        reads = res["reads"]
        reads_all.append(reads)
        for q in range(layout_q):
            total_q += 1
            correct_reads += (reads[q]["marks"] if q < len(reads) else None) == ans[q]
        score, flagged = grade(reads, key)
        exp = sum(len(a) == 1 and a[0] == key[q] for q, a in enumerate(ans))
        score_ok += (score == exp) and (len(flagged) == sum(len(a) != 1 for a in ans))
        if i == 0:
            first = (photo, res, score, flagged)
    return reads_all, correct_reads, total_q, score_ok, first


def demo():
    L = Layout()
    key, students = simulate_students(15, 0, L)
    reads_all, ok, n, score_ok, (photo, res, score, flagged) = evaluate(key, students, L.n_choices, L.n_questions)
    print(f"[template A: 1 column, 4 choices, corner markers, rectified via {res['mode']}]")
    print(f"student 1: score {score}/{L.n_questions}, flagged for manual review: {flagged}")
    print(f"bubble reading accuracy {100*ok/n:.1f}% ({ok}/{n}) | scores + flags exactly right for {score_ok}/{len(students)} sheets")
    fac = item_analysis(reads_all, key)
    print("item facility per question:", np.round(fac, 2).tolist())

    sheet_pen, photo_pen = annotate_graded(res, key, photo)
    save_image(HERE / "results" / "graded_sheet.png", sheet_pen)
    save_image(HERE / "results" / "graded_photo.png", photo_pen)
    save_image(HERE / "results" / "rectified_sheet.png", res["sheet"])
    save_image(HERE / "results" / "blank_template.png", make_template(layout=L))
    export_csv([(f"student_{i+1:02d}", r) for i, r in enumerate(reads_all)], HERE / "results" / "grades.csv", key)

    # generality test: a DIFFERENT template - 2 columns, 5 choices, no corner markers (page outline is used instead)
    L2 = Layout(n_questions=24, n_choices=5, n_cols=2, markers=False)
    key2, st2 = simulate_students(8, 1, L2)
    _, ok2, n2, score_ok2, (_, res2, *_ ) = evaluate(key2, st2, L2.n_choices, L2.n_questions)
    print(f"[template B: 2 columns, 5 choices, NO markers, rectified via {res2['mode']}] "
          f"reading accuracy {100*ok2/n2:.1f}% ({ok2}/{n2}) | scores+flags right for {score_ok2}/{len(st2)} sheets")
    save_image(HERE / "results" / "template_B_graded.png", annotate_graded(res2, key2)[0])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 3))
    plt.bar(range(1, L.n_questions + 1), fac, color="#3b7dd8")
    plt.xlabel("question"); plt.ylabel("facility (fraction correct)"); plt.ylim(0, 1); plt.title("Item analysis")
    plt.tight_layout(); plt.savefig(HERE / "results" / "item_analysis.png", dpi=110)
    h, w = photo.shape[:2]
    save_gif([label(photo, "1. phone photo"), label(cv2.resize(res["sheet"], (w, h)), "2. rectified"),
              label(photo_pen, f"3. graded: {score}/{L.n_questions}")], HERE / "demo.gif", fps=1)


def demo_mine(n=12):
    """Run the grader on YOUR template (src/my_template.py) with simulated, photographed students."""
    rng = np.random.default_rng(7)
    tpl = make_my_template()
    key = rng.integers(0, 4, MY_NQ)
    students = []
    for s in range(n):
        ans = [[int(key[q])] if rng.random() < 0.7 else [int(rng.choice([c for c in range(4) if c != key[q]]))] for q in range(MY_NQ)]
        if s % 3 == 0:
            ans[int(rng.integers(0, MY_NQ))] = []                       # a blank
        if s % 4 == 0:
            q = int(rng.integers(0, MY_NQ)); ans[q] = ans[q] + [(ans[q][0] + 1) % 4]   # a double mark
        sheet = fill_my_sheet(tpl, ans, rng)
        quad = np.float32([[50, 50], [1050, 40], [1070, 1450], [30, 1460]]) + rng.uniform(-30, 30, (4, 2)).astype(np.float32)
        photo, _ = synth.perspective_photo(sheet, (1100, 1500), quad, seed=s)
        students.append((photo, ans))
    reads_all, ok, tot, score_ok, (photo, res, score, flagged) = evaluate(key, students, 4, MY_NQ)
    print(f"[YOUR template: 10 questions, A-D, markers] found {len(res['reads'])} questions via {res['mode']}")
    print(f"bubble reading accuracy {100*ok/tot:.1f}% ({ok}/{tot}) | scores + flags exactly right for {score_ok}/{n} sheets")
    print(f"student 1: {score}/{MY_NQ}, flagged: {flagged}")
    sheet_pen, photo_pen = annotate_graded(res, key, photo)
    save_image(HERE / "results" / "my_template_blank.png", tpl)
    save_image(HERE / "results" / "my_template_graded_photo.png", photo_pen)
    export_csv([(f"student_{i+1:02d}", r) for i, r in enumerate(reads_all)], HERE / "results" / "my_template_grades.csv", key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--demo-mine", action="store_true", help="demo on the template in src/my_template.py")
    ap.add_argument("--make-template")
    ap.add_argument("--sheets", nargs="+")
    ap.add_argument("--key", help="comma separated answer key, e.g. A,C,B,D")
    ap.add_argument("--choices", type=int, default=4, help="options per question (4 for A-D, 5 for A-E)")
    ap.add_argument("--csv", help="write all grades to this CSV file")
    ap.add_argument("--out-dir", help="save red-pen marked photos here")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.demo_mine:
        demo_mine()
    elif a.make_template:
        save_image(a.make_template, make_template(layout=Layout()))
        print("wrote", a.make_template)
    elif a.sheets and a.key:
        key = ["ABCDEFGH".index(c.strip().upper()) for c in a.key.split(",")]
        rows = []
        for p in a.sheets:
            img = load_image(p)
            res = read_sheet_full(img, a.choices)
            score, flagged = grade(res["reads"], key)
            print(f"{p}: {score}/{len(key)}  (found {len(res['reads'])} questions; flagged for review: {flagged})")
            rows.append((Path(p).name, res["reads"]))
            if a.out_dir:
                save_image(Path(a.out_dir) / f"graded_{Path(p).name}", annotate_graded(res, key, img)[1])
        if a.csv:
            export_csv(rows, a.csv, key)
            print("wrote", a.csv)
    else:
        ap.print_help()
