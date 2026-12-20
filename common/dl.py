"""Deep-learning helpers shared by the Keras projects: data pipeline, transfer learning, metrics, Grad-CAM.

Everything TensorFlow/Keras is imported lazily so the classical (OpenCV / scikit-learn) parts of the portfolio
work without it. Colab already has TensorFlow installed.
Set the environment variable CV_OFFLINE=1 to build models WITHOUT downloading ImageNet weights (smoke tests only).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    import keras
    keras.utils.set_random_seed(seed)


# ------------------------------------------------------------------ data
def list_image_folder(root):
    """root/<class_name>/*.jpg  ->  (paths, int labels, class_names). Classes are sorted alphabetically."""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    paths, labels = [], []
    for i, c in enumerate(classes):
        for p in sorted((root / c).rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                paths.append(str(p))
                labels.append(i)
    if not paths:
        raise FileNotFoundError(f"No images found under {root}")
    return paths, np.array(labels), classes


def stratified_split(paths, labels, val_frac=0.15, test_frac=0.15, seed=42, max_per_class=None):
    """Return dict(train/val/test -> (paths, labels)). Optionally cap images per class (faster Colab runs)."""
    from sklearn.model_selection import train_test_split
    paths, labels = np.array(paths), np.asarray(labels)
    if max_per_class:
        rng = np.random.default_rng(seed)
        keep = np.concatenate([rng.permutation(np.where(labels == c)[0])[:max_per_class] for c in np.unique(labels)])
        paths, labels = paths[keep], labels[keep]
    p_tr, p_te, y_tr, y_te = train_test_split(paths, labels, test_size=test_frac, stratify=labels, random_state=seed)
    p_tr, p_va, y_tr, y_va = train_test_split(p_tr, y_tr, test_size=val_frac / (1 - test_frac), stratify=y_tr,
                                              random_state=seed)
    return {"train": (list(p_tr), y_tr), "val": (list(p_va), y_va), "test": (list(p_te), y_te)}


def _make_sequence_class():
    import keras

    class ImageSequence(keras.utils.PyDataset):
        """Loads and (optionally) augments batches from disk on the fly - low memory, works for any dataset size."""

        def __init__(self, paths, labels, size=(224, 224), batch_size=32, shuffle=False, augment=False, seed=0, **kw):
            super().__init__(**kw)
            self.paths, self.labels = list(paths), np.asarray(labels)
            self.size, self.batch_size, self.shuffle, self.augment = tuple(size), batch_size, shuffle, augment
            self.rng = np.random.default_rng(seed)
            self.order = np.arange(len(self.paths))
            if shuffle:
                self.rng.shuffle(self.order)

        def __len__(self):
            return math.ceil(len(self.paths) / self.batch_size)

        def _load(self, p):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise IOError(p)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.size[::-1], interpolation=cv2.INTER_AREA)
            if self.augment:
                if self.rng.random() < 0.5:
                    img = img[:, ::-1]
                a, s = self.rng.uniform(-15, 15), self.rng.uniform(0.9, 1.1)
                M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), a, s)
                img = cv2.warpAffine(np.ascontiguousarray(img), M, (img.shape[1], img.shape[0]),
                                     borderMode=cv2.BORDER_REFLECT)
                img = np.clip(img.astype(np.float32) * self.rng.uniform(0.85, 1.15), 0, 255)
            return img.astype(np.float32)

        def __getitem__(self, i):
            idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
            x = np.stack([self._load(self.paths[j]) for j in idx])
            return x, self.labels[idx]

        def on_epoch_end(self):
            if self.shuffle:
                self.rng.shuffle(self.order)

    return ImageSequence


def make_sequences(splits, size=(224, 224), batch_size=32, seed=0):
    """splits from stratified_split -> dict of keras Sequences (train is shuffled + augmented)."""
    Seq = _make_sequence_class()
    out = {}
    for name, (p, y) in splits.items():
        tr = name == "train"
        out[name] = Seq(p, y, size=size, batch_size=batch_size, shuffle=tr, augment=tr, seed=seed)
    return out


def class_weights(labels):
    """'Balanced' class weights: rare classes count more. Essential for imbalanced data such as chest X-rays."""
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    return {int(c): float(len(labels) / (len(classes) * n)) for c, n in zip(classes, counts)}


# ------------------------------------------------------------------ models
def build_transfer_model(n_classes, input_shape=(224, 224, 3), weights="imagenet", dropout=0.3, lr=1e-3):
    """Frozen MobileNetV2 backbone + new softmax head. Input: float images in 0..255 (rescaling is inside)."""
    import keras
    if os.environ.get("CV_OFFLINE") == "1":
        weights = None
    base = keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights=weights)
    base.trainable = False
    inp = keras.Input(input_shape)
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)       # MobileNetV2 expects inputs in [-1, 1]
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    out = keras.layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="transfer_mobilenetv2")
    model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def find_base(model):
    import keras
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("No nested backbone model found.")


def fit_model(model, train, val=None, epochs=5, class_weight=None, callbacks=None, verbose=2):
    h = model.fit(train, validation_data=val, epochs=epochs, class_weight=class_weight, callbacks=callbacks,
                  verbose=verbose)
    return h.history


def fine_tune(model, train, val=None, epochs=3, lr=1e-5, unfreeze_from=100, class_weight=None, verbose=2):
    """Second phase: unfreeze the top of the backbone and train gently with a tiny learning rate."""
    import keras
    base = find_base(model)
    base.trainable = True
    for l in base.layers[:unfreeze_from]:
        l.trainable = False
    model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return fit_model(model, train, val, epochs, class_weight, verbose=verbose)


# ------------------------------------------------------------------ evaluation
def predict_probs(model, data, batch_size=64):
    return model.predict(data, batch_size=batch_size, verbose=0) if isinstance(data, np.ndarray) \
        else model.predict(data, verbose=0)


def classification_metrics(y_true, y_pred, class_names):
    """Accuracy, per-class precision/recall/F1 and the confusion matrix as plain python (JSON-safe)."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(class_names)), average=None,
                                                 zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                          for i, c in enumerate(class_names)},
            "macro_f1": float(np.mean(f)),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(len(class_names))).tolist()}


def plot_confusion_matrix(cm, class_names, path=None, normalize=True, title="Confusion matrix", figsize=None):
    import matplotlib.pyplot as plt
    cm = np.array(cm, dtype=float)
    shown = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    n = len(class_names)
    fig, ax = plt.subplots(figsize=figsize or (max(4, 0.45 * n + 3), max(4, 0.45 * n + 2.5)))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=8); ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    if n <= 12:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]:.0f}" if not normalize else f"{shown[i, j]:.2f}", ha="center", va="center",
                        color="white" if shown[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig


def plot_history(history, path=None):
    import matplotlib.pyplot as plt
    keys = [k for k in history if not k.startswith("val_")]
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.5))
    for ax, k in zip(np.atleast_1d(axes), keys):
        ax.plot(history[k], label="train")
        if f"val_{k}" in history:
            ax.plot(history[f"val_{k}"], label="val")
        ax.set_title(k); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------ explainability: Grad-CAM
def gradcam(model, img_rgb_uint8, class_idx=None):
    """Grad-CAM: which image regions pushed the model towards `class_idx` (default: its top prediction).

    Works with models from `build_transfer_model`. Returns (cam in [0,1] at image size, class_idx, probs).
    """
    import keras
    import tensorflow as tf
    base = find_base(model)
    gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    dense = [l for l in model.layers if isinstance(l, keras.layers.Dense)][-1]
    h, w = model.input_shape[1:3]
    x = cv2.resize(img_rgb_uint8, (w, h), interpolation=cv2.INTER_AREA).astype("float32")[None]
    x = x / 127.5 - 1.0
    with tf.GradientTape() as tape:
        conv = base(x, training=False)
        tape.watch(conv)
        probs = dense(gap(conv))
        if class_idx is None:
            class_idx = int(tf.argmax(probs[0]))
        score = probs[:, class_idx]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = cv2.resize(cam, (img_rgb_uint8.shape[1], img_rgb_uint8.shape[0]))
    return cam, class_idx, probs[0].numpy()


def overlay_heatmap(img_rgb_uint8, heat01, alpha=0.45):
    """Blend a [0,1] heat map (JET colours) over an RGB image. Returns RGB uint8."""
    heat = cv2.applyColorMap((np.clip(heat01, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return (img_rgb_uint8 * (1 - alpha) + heat * alpha).astype(np.uint8)
