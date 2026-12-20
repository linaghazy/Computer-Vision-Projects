"""Tiny synthetic datasets so every ML notebook can be smoke-tested in seconds (no downloads, no GPU).
They are NOT meaningful data - real results come from the real datasets named in each project's README."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def make_folder_dataset(root, class_names, n_per_class=40, size=96, gray=False, seed=0):
    """root/<class>/img_xxx.png. Each class has its own colour tint and number of blobs."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for ci, name in enumerate(class_names):
        (root / name).mkdir(parents=True, exist_ok=True)
        tint = np.array([60 + 160 * ((ci * 53) % 7) / 6, 60 + 160 * ((ci * 29) % 5) / 4, 60 + 160 * ((ci * 17) % 3) / 2])
        for i in range(n_per_class):
            img = np.clip(rng.normal(tint, 25, (size, size, 3)), 0, 255).astype(np.uint8)
            for _ in range(2 + ci * 2):
                cv2.circle(img, (int(rng.integers(8, size - 8)), int(rng.integers(8, size - 8))), int(rng.integers(3, 8)),
                           (230 - 40 * (ci % 3),) * 3, -1)
            if gray:
                img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(root / name / f"img_{i:03d}.png"), img)
    return str(root)


def make_ahcd_csvs(folder, n_classes=28, n_train=20, n_test=5, seed=0):
    """Write CSVs in the same layout as the Kaggle 'Arabic Handwritten Characters Dataset' (32x32, labels 1..28)."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def one(cls):
        img = np.zeros((32, 32), np.uint8)
        a = np.pi * cls / n_classes
        c = np.array([16, 16]) + rng.integers(-2, 3, 2)
        d = np.array([np.cos(a), np.sin(a)]) * 11
        cv2.line(img, tuple((c - d).astype(int)), tuple((c + d).astype(int)), 255, 2)
        cv2.circle(img, (int(8 + (cls % 5) * 4), int(6 + (cls // 5) * 3)), 2, 255, -1)
        return np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)

    for split, n in (("Train", n_train), ("Test", n_test)):
        X = np.stack([one(c).ravel() for c in range(n_classes) for _ in range(n)])
        y = np.repeat(np.arange(1, n_classes + 1), n)[:, None]
        np.savetxt(folder / f"csv{split}Images {len(X)}x1024.csv", X, delimiter=",", fmt="%d")
        np.savetxt(folder / f"csv{split}Label {len(X)}x1.csv", y, delimiter=",", fmt="%d")
    return str(folder)


def synth_crowd(h=384, w=512, n=None, seed=0):
    """Fake 'crowd': n dark heads (ellipses, bigger near the bottom = closer) on a textured ground. Returns img, points."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(15, 220)) if n is None else n
    bg = np.clip(rng.normal(150, 12, (h, w, 3)), 0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.2)
    pts = []
    for _ in range(n):
        y = rng.uniform(0.15 * h, 0.95 * h)
        x = rng.uniform(0.03 * w, 0.97 * w)
        r = 3 + 7 * (y / h)
        col = tuple(int(c) for c in rng.integers(15, 70, 3))
        cv2.ellipse(bg, (int(x), int(y)), (int(r), int(r * 1.15)), 0, 0, 360, col, -1, cv2.LINE_AA)
        cv2.ellipse(bg, (int(x), int(y + r * 1.9)), (int(r * 1.5), int(r * 1.8)), 0, 0, 360,
                    tuple(int(c) for c in rng.integers(60, 200, 3)), -1, cv2.LINE_AA)
        pts.append((x, y))
    return bg, np.array(pts, np.float32)


def synth_xray_folder(root, n_per_class=40, size=128, seed=0, imbalance=2):
    """NORMAL vs PNEUMONIA toy images: PNEUMONIA gets a bright cloudy patch. Imbalanced like the real dataset."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    for cls, n in (("NORMAL", n_per_class), ("PNEUMONIA", n_per_class * imbalance)):
        (root / cls).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            lung = 90 * np.exp(-(((xx - size * .3) / (size * .18)) ** 2 + ((yy - size * .5) / (size * .3)) ** 2)) \
                + 90 * np.exp(-(((xx - size * .7) / (size * .18)) ** 2 + ((yy - size * .5) / (size * .3)) ** 2))
            img = 40 + lung + rng.normal(0, 10, (size, size))
            if cls == "PNEUMONIA":
                cx, cy = rng.choice([size * .3, size * .7]), rng.uniform(size * .35, size * .65)
                img += 70 * np.exp(-(((xx - cx) / (size * .1)) ** 2 + ((yy - cy) / (size * .12)) ** 2))
            cv2.imwrite(str(root / cls / f"{cls}_{i:03d}.png"), np.clip(img, 0, 255).astype(np.uint8))
    return str(root)


def make_vehicle_crops(root, n_per_class=40, size=128, seed=0):
    """Toy vehicle crops (top view) per class folder - only for smoke-testing the classifier code path."""
    from .synth import VEHICLE_SIZES
    rng = np.random.default_rng(seed)
    root = Path(root)
    for cls, (w, l) in VEHICLE_SIZES.items():
        (root / cls).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img = np.clip(rng.normal(75, 6, (size, size, 3)), 0, 255).astype(np.uint8)
            sc = rng.uniform(0.9, 1.1) * 0.9
            ww, ll = int(w * sc * 1.1), int(l * sc * 1.1)
            x0, y0 = (size - ww) // 2, (size - ll) // 2
            cv2.rectangle(img, (x0, y0), (x0 + ww, y0 + ll), tuple(int(c) for c in rng.integers(40, 230, 3)), -1)
            cv2.imwrite(str(root / cls / f"{cls}_{i:03d}.png"), img)
    return str(root)
