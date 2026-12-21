"""Crowd density estimation: a classical texture baseline and a learned density-map network.

Levels: SAFE / CAUTION / OVERCROWDED from the estimated head count (thresholds are YOURS to calibrate per scene).
Creative extra: a colour heat map of where people are packed, plus a traffic-light banner.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

DENSITY_SCALE = 100.0      # training targets are multiplied by this (keeps the loss numerically sensible)
STRIDE = 16                # the network predicts one density value per 16x16 pixel cell
LEVELS = ["SAFE", "CAUTION", "OVERCROWDED"]
LEVEL_COLORS = {"SAFE": (60, 190, 60), "CAUTION": (0, 190, 255), "OVERCROWDED": (50, 50, 230)}   # BGR


# ------------------------------------------------------------------ classical baseline (no training)
def edge_density_map(img_bgr, win=31):
    """Local gradient energy: crowds are full of small edges (heads, shoulders, limbs), empty ground is smooth."""
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1.0)
    return cv2.boxFilter(mag, -1, (win, win), normalize=True) / 255.0


def edge_density_score(img_bgr):
    """One number per image (higher = more crowded). Only a *relative* indicator."""
    return float(edge_density_map(img_bgr).mean())


# ------------------------------------------------------------------ levels + visualisation
def level_from_count(count, thresholds=(100, 250)):
    return LEVELS[0] if count < thresholds[0] else LEVELS[1] if count < thresholds[1] else LEVELS[2]


def heat_overlay(img_bgr, heat, alpha=0.5, gamma=0.6):
    h = heat / (heat.max() + 1e-8)
    h = cv2.resize(h, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)
    col = cv2.applyColorMap((np.clip(h, 0, 1) ** gamma * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img_bgr, 1 - alpha, col, alpha, 0)


def add_banner(img_bgr, text, level):
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), LEVEL_COLORS[level], -1)
    cv2.putText(out, f"{level}   {text}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ learned density-map regression
def points_to_density(points, shape_hw, sigma=8, stride=STRIDE):
    """Head annotations -> smooth density map whose SUM equals the head count, pooled to 1/stride resolution."""
    h, w = shape_hw
    imp = np.zeros((h, w), np.float32)
    for x, y in points:
        if 0 <= int(y) < h and 0 <= int(x) < w:
            imp[int(y), int(x)] += 1
    dens = cv2.GaussianBlur(imp, (0, 0), sigma)               # a Gaussian blur keeps the sum
    H2, W2 = h // stride, w // stride
    return dens[:H2 * stride, :W2 * stride].reshape(H2, stride, W2, stride).sum((1, 3))


def mobilenet_trunk(weights="imagenet", layer="block_12_add"):
    """MobileNetV2 up to `layer` (stride-16 features, 96 channels) for images of ANY size."""
    import keras
    if os.environ.get("CV_OFFLINE") == "1":
        weights = None
    try:
        base = keras.applications.MobileNetV2(input_shape=(None, None, 3), include_top=False, weights=weights)
    except Exception:                                              # some Keras versions want a fixed shape for weights
        fixed = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=weights)
        base = keras.applications.MobileNetV2(input_shape=(None, None, 3), include_top=False, weights=None)
        base.set_weights(fixed.get_weights())
    return keras.Model(base.input, base.get_layer(layer).output, name="mobilenet_trunk")


def build_density_net(weights="imagenet", lr=1e-3, freeze_trunk=True):
    import keras
    from keras import layers
    trunk = mobilenet_trunk(weights)
    trunk.trainable = not freeze_trunk
    inp = keras.Input((None, None, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
    x = trunk(x, training=False)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(1, 1, activation="relu")(x)
    model = keras.Model(inp, out, name="crowd_density_net")
    model.compile(keras.optimizers.Adam(lr), "mse")
    return model


def estimate(model, img_bgr, max_side=1280):
    """Return (estimated head count, density map at 1/16 resolution)."""
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, None, fx=s, fy=s)
        h, w = img_bgr.shape[:2]
    ph, pw = (-h) % 32, (-w) % 32
    rgb = cv2.cvtColor(cv2.copyMakeBorder(img_bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT), cv2.COLOR_BGR2RGB)
    d = model.predict(rgb[None].astype("float32"), verbose=0)[0, :, :, 0] / DENSITY_SCALE
    d = d[: (h + STRIDE - 1) // STRIDE, : (w + STRIDE - 1) // STRIDE]
    return float(d.sum()), d


def _crowd_sequence():
    import keras

    class CrowdSequence(keras.utils.PyDataset):
        """Random crops of crowd images + their density maps (augmented with horizontal flips)."""

        def __init__(self, items, crop=384, batch_size=8, steps=100, sigma=8, seed=0, **kw):
            super().__init__(**kw)
            self.items, self.crop, self.bs, self.steps, self.sigma = items, crop, batch_size, steps, sigma
            self.rng = np.random.default_rng(seed)

        def __len__(self):
            return self.steps

        def __getitem__(self, i):
            xs, ys = [], []
            for _ in range(self.bs):
                path, pts = self.items[int(self.rng.integers(len(self.items)))]
                img = cv2.imread(str(path))
                pts = np.asarray(pts, np.float32).reshape(-1, 2)
                c = self.crop
                if img.shape[0] < c or img.shape[1] < c:
                    img = cv2.copyMakeBorder(img, 0, max(0, c - img.shape[0]), 0, max(0, c - img.shape[1]), cv2.BORDER_REFLECT)
                y0 = int(self.rng.integers(0, img.shape[0] - c + 1))
                x0 = int(self.rng.integers(0, img.shape[1] - c + 1))
                crop = img[y0:y0 + c, x0:x0 + c]
                p = pts - [x0, y0]
                p = p[(p[:, 0] >= 0) & (p[:, 0] < c) & (p[:, 1] >= 0) & (p[:, 1] < c)]
                if self.rng.random() < 0.5:
                    crop = crop[:, ::-1]
                    if len(p):
                        p = np.column_stack([c - 1 - p[:, 0], p[:, 1]])
                xs.append(cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_BGR2RGB).astype(np.float32))
                ys.append(points_to_density(p, (c, c), self.sigma)[..., None] * DENSITY_SCALE)
            return np.stack(xs), np.stack(ys).astype(np.float32)

    return CrowdSequence


def make_sequence(items, **kw):
    return _crowd_sequence()(items, **kw)


# ------------------------------------------------------------------ ShanghaiTech loader
def load_shanghaitech(root, part="B", split="train"):
    """Return [(image_path, points Nx2), ...] from the original ShanghaiTech folder layout
    (part_B_final/train_data/images/IMG_1.jpg + ground_truth/GT_IMG_1.mat)."""
    from scipy.io import loadmat
    root = Path(root)
    part_dir = next((p for p in root.rglob("*") if p.is_dir() and p.name.lower() == f"part_{part.lower()}_final"), None)
    if part_dir is None:
        raise FileNotFoundError(f"part_{part}_final not found under {root}")
    items = []
    for p in sorted((part_dir / f"{split}_data" / "images").glob("*.jpg")):
        gt = part_dir / f"{split}_data" / "ground_truth" / f"GT_{p.stem}.mat"
        pts = loadmat(gt)["image_info"][0, 0][0, 0][0]
        items.append((str(p), np.asarray(pts, np.float32)))
    return items


# ------------------------------------------------------------------ count-only data (Hugging Face copy of ShanghaiTech)
def export_shanghaitech_hf(dest, part="B", width=512, repo="KTAEHWA/shanghaitech-crowd-counting"):
    """The public Hugging Face copy of ShanghaiTech has the images and the TRUE HEAD COUNT per image, but not the
    head coordinates. Images are resized to `width` px wide (the count does not change). Returns
    (train_items, test_items) shaped like load_shanghaitech(), but each 'points' array is a dummy of the right LENGTH
    (so len(points) is the true count): use make_count_sequence() to train, never points_to_density()."""
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    dest = Path(dest)
    files = list_repo_files(repo, repo_type="dataset")
    out = {}
    for split in ("train", "test"):
        items = []
        for f in sorted(x for x in files if x.startswith(f"data/part_{part}_{split}") and x.endswith(".parquet")):
            pf = pq.ParquetFile(hf_hub_download(repo, f, repo_type="dataset"))
            for g in range(pf.num_row_groups):
                for r in pf.read_row_group(g).to_pylist():
                    img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                    s = width / img.shape[1]
                    img = cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
                    d = dest / split
                    d.mkdir(parents=True, exist_ok=True)
                    path = d / r["file_name"]
                    cv2.imwrite(str(path), img)
                    items.append((str(path), np.zeros((int(r["count"]), 2), np.float32)))
        out[split] = items
    return out["train"], out["test"]


def build_count_trainer(net):
    """Wrap the density net so that the SUM of its density map is trained to match the image's head count
    (weak supervision: no head coordinates needed). Training the wrapper trains `net`, so heat maps still work."""
    import keras
    from keras import layers
    total = layers.Lambda(lambda t: keras.ops.sum(t, axis=(1, 2, 3)), name="density_sum")(net.output)
    wrapper = keras.Model(net.input, total, name="count_trainer")
    wrapper.compile(keras.optimizers.Adam(1e-3), "mae")
    return wrapper


def _count_sequence():
    import keras

    class CountSequence(keras.utils.PyDataset):
        """Whole images (already resized to one width) + their head count; random horizontal flips."""

        def __init__(self, items, batch_size=4, steps=100, seed=0, **kw):
            super().__init__(**kw)
            self.items, self.bs, self.steps = items, batch_size, steps
            self.rng = np.random.default_rng(seed)

        def __len__(self):
            return self.steps

        def __getitem__(self, i):
            xs, ys = [], []
            for _ in range(self.bs):
                path, pts = self.items[int(self.rng.integers(len(self.items)))]
                img = cv2.imread(str(path))
                if self.rng.random() < 0.5:
                    img = img[:, ::-1]
                img = cv2.resize(cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2RGB), (512, 384))
                xs.append(img.astype(np.float32))
                ys.append(len(pts) * DENSITY_SCALE)
            return np.stack(xs), np.asarray(ys, np.float32)

    return CountSequence


def make_count_sequence(items, **kw):
    return _count_sequence()(items, **kw)
