"""A small CNN for 32x32 grayscale character images, plus a helper to find the most confused letter pairs."""
from __future__ import annotations

import numpy as np


def build_cnn(n_classes=28, input_shape=(32, 32, 1), lr=1e-3):
    import keras
    from keras import layers

    def block(x, f):
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)      # 0.9 (not the 0.99 default): running stats keep up with fast-changing weights
        return layers.Activation("relu")(x)

    inp = keras.Input(input_shape)
    # light augmentation (active only during training): handwriting varies in slant, position and size
    x = layers.RandomRotation(0.06)(inp)
    x = layers.RandomTranslation(0.08, 0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    for f in (32, 64, 128):
        x = block(x, f)
        x = block(x, f)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inp, out, name="arabic_char_cnn")
    model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def top_confused_pairs(cm, names, k=6):
    """Largest off-diagonal entries of the confusion matrix: [(true, predicted, count), ...]."""
    cm = np.array(cm)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:k], off.shape))[0]
    return [(names[i], names[j], int(off[i, j])) for i, j in idx if off[i, j] > 0]
