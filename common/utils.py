"""Shared helpers used by every project in this portfolio."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------- I/O
def load_image(path: str | os.PathLike) -> np.ndarray:
    """Read an image as BGR uint8. Raises a clear error if the file is missing."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def save_image(path: str | os.PathLike, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def bgr2rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def show(images, titles=None, figsize=(12, 5), save_to=None):
    """Display one or more BGR/gray images side by side (works in Colab and Jupyter)."""
    import matplotlib.pyplot as plt

    if isinstance(images, np.ndarray):
        images = [images]
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    axes = np.atleast_1d(axes)
    for i, ax in enumerate(axes):
        im = images[i]
        if im.ndim == 2:
            ax.imshow(im, cmap="gray")
        else:
            ax.imshow(bgr2rgb(im))
        ax.axis("off")
        if titles is not None:
            ax.set_title(titles[i])
    plt.tight_layout()
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_to, dpi=110, bbox_inches="tight")
    plt.show()
    return fig


def save_gif(frames, path, fps=2, max_width=640):
    """Save a list of BGR/gray frames as a looping GIF (used for README demos)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pil = []
    for f in frames:
        if f.ndim == 2:
            f = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        h, w = f.shape[:2]
        if w > max_width:
            f = cv2.resize(f, (max_width, int(h * max_width / w)), interpolation=cv2.INTER_AREA)
        pil.append(Image.fromarray(bgr2rgb(f)))
    # all frames must share a size
    size = pil[0].size
    pil = [p.resize(size) for p in pil]
    pil[0].save(path, save_all=True, append_images=pil[1:], duration=int(1000 / fps), loop=0)


def label(img: np.ndarray, text: str, scale=0.8) -> np.ndarray:
    """Return a copy of `img` with a caption banner on top (for before/after GIFs)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], int(36 * scale) + 8), (0, 0, 0), -1)
    cv2.putText(out, text, (8, int(28 * scale) + 4), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- geometry
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def four_point_transform(img: np.ndarray, corners: np.ndarray, out_size=None):
    """Perspective-rectify the quadrilateral `corners` of `img` into a flat rectangle.

    Returns (warped, H). If `out_size` (w, h) is None it is estimated from the corner distances.
    """
    tl, tr, br, bl = order_corners(corners)
    if out_size is None:
        w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    else:
        w, h = out_size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    return cv2.warpPerspective(img, H, (w, h)), H


def find_largest_quad(binary: np.ndarray, min_area_frac=0.1):
    """Return the 4 corners of the largest 4-sided contour in a binary image, or None."""
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    min_area = min_area_frac * binary.shape[0] * binary.shape[1]
    for c in cnts[:8]:
        if cv2.contourArea(c) < min_area:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.05, 0.08):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_corners(approx.reshape(4, 2))
    return None


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]
