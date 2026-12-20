"""Arabic handwritten character data: the 28 letters, CSV loader (Kaggle AHCD layout) and canvas preprocessing."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

# Alphabet order = label order 1..28 in the AHCD dataset
LETTERS = ["ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر", "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف", "ق", "ك",
           "ل", "م", "ن", "ه", "و", "ي"]
NAMES = ["alef", "baa", "taa", "thaa", "jeem", "haa", "khaa", "dal", "thal", "raa", "zay", "seen", "sheen", "sad", "dad",
         "tah", "zah", "ain", "ghain", "faa", "qaf", "kaf", "lam", "meem", "noon", "heh", "waw", "yaa"]
CLASS_LABELS = [f"{n} ({l})" for n, l in zip(NAMES, LETTERS)]


def _find(folder, pattern):
    hits = [p for p in Path(folder).rglob("*.csv") if re.search(pattern, p.name, re.I)]
    if not hits:
        raise FileNotFoundError(f"No CSV matching '{pattern}' in {folder}")
    return hits[0]


def load_ahcd(folder, transpose=True):
    """Load the Kaggle 'Arabic Handwritten Characters Dataset' CSVs (32x32 images, labels 1..28).

    Returns x_train, y_train, x_test, y_test (images float32 in [0,1], shape N x 32 x 32 x 1, labels 0..27).
    The original images are stored transposed - leave transpose=True unless the sample grid looks mirrored/rotated.
    """
    def imgs(p):
        a = np.loadtxt(p, delimiter=",", dtype=np.uint8).reshape(-1, 32, 32)
        return (np.transpose(a, (0, 2, 1)) if transpose else a).astype(np.float32)[..., None] / 255.0

    x_tr = imgs(_find(folder, r"train.*images"))
    y_tr = np.loadtxt(_find(folder, r"train.*label"), delimiter=",", dtype=int).ravel() - 1
    x_te = imgs(_find(folder, r"test.*images"))
    y_te = np.loadtxt(_find(folder, r"test.*label"), delimiter=",", dtype=int).ravel() - 1
    return x_tr, y_tr, x_te, y_te


def load_image_folder_gray(root, size=32, test_frac=0.2, seed=42):
    """Alternative dataset layout (e.g. Hijja): root/<class>/*.png -> 32x32 grayscale arrays + stratified split."""
    from common.dl import list_image_folder, stratified_split
    paths, labels, classes = list_image_folder(root)
    sp = stratified_split(paths, labels, val_frac=0.0001, test_frac=test_frac, seed=seed)

    def load(ps):
        return np.stack([cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_AREA)
                         for p in ps]).astype(np.float32)[..., None] / 255.0

    tr_p, tr_y = sp["train"]
    va_p, va_y = sp["val"]
    te_p, te_y = sp["test"]
    return load(list(tr_p) + list(va_p)), np.concatenate([tr_y, va_y]), load(te_p), te_y, classes


def background_is_light(x):
    """True if the border pixels of the training images are mostly bright (dark ink on white paper)."""
    border = np.concatenate([x[:, 0].ravel(), x[:, -1].ravel(), x[:, :, 0].ravel(), x[:, :, -1].ravel()])
    return bool(border.mean() > 0.5)


def preprocess_drawing(img, light_background=False, size=32, pad=3):
    """Turn a hand-drawn canvas (any size, RGB/RGBA/gray) into a 1 x 32 x 32 x 1 model input.

    Finds the stroke bounding box, centres it in a square, resizes, and matches the dataset's ink/background colours.
    Returns None if the canvas is empty.
    """
    img = np.asarray(img)
    if img.ndim == 3 and img.shape[2] == 4:             # RGBA canvas: strokes live in the alpha channel
        alpha = img[..., 3]
        gray = cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        ink = np.where(alpha > 10, np.maximum(255 - gray if gray[alpha > 10].mean() > 127 else gray, 120), 0).astype(np.float32)
    else:
        gray = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img.astype(np.uint8)
        gray = gray.astype(np.float32)
        ink = 255 - gray if gray.mean() > 127 else gray           # make ink bright on dark
    ys, xs = np.where(ink > 40)
    if len(ys) < 10:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    s = max(crop.shape)
    sq = np.zeros((s, s), np.float32)
    oy, ox = (s - crop.shape[0]) // 2, (s - crop.shape[1]) // 2
    sq[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    inner = size - 2 * pad
    sq = cv2.resize(sq, (inner, inner), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.float32)
    out[pad:pad + inner, pad:pad + inner] = sq
    out = np.clip(out / max(out.max(), 1e-6), 0, 1)
    if light_background:
        out = 1 - out
    return out[None, :, :, None]


def export_hijja_hf(dest, per_class=400, repo="arbml/Hijja2", seed=0):
    """Hijja (children's handwritten Arabic letters) from the Hugging Face Hub - no account needed.
    Writes up to `per_class` grayscale images per letter into dest/<letter>/*.png and returns (dest, counts)."""
    import io
    import re
    from datasets import Image as HFImage, load_dataset
    from PIL import Image
    ds = load_dataset(repo, split="train", streaming=True).cast_column("image", HFImage(decode=False))
    names = ds.features["label"].names
    safe = [re.sub(r"[^0-9A-Za-z]+", "_", n).strip("_") for n in names]
    counts = {n: 0 for n in safe}
    dest = Path(dest)
    for n in safe:
        (dest / n).mkdir(parents=True, exist_ok=True)
    for row in ds.shuffle(seed=seed, buffer_size=5000):
        n = safe[row["label"]]
        if counts[n] < per_class:
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("L").save(dest / n / f"{counts[n]:04d}.png")
            counts[n] += 1
        if all(c >= per_class for c in counts.values()):
            break
    return str(dest), counts
