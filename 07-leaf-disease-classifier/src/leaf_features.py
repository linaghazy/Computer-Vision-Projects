"""Classical baseline (Week 11): hand-crafted colour + texture features -> k-nearest-neighbours."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import local_binary_pattern


def extract_features(img_rgb, size=128):
    """Colour histogram (HSV) + colour moments + LBP texture histogram = 3*16 + 6 + 10 = 64 numbers per image."""
    img = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    feats = []
    for ch, rng in zip(range(3), ((0, 180), (0, 256), (0, 256))):
        h = cv2.calcHist([hsv], [ch], None, [16], rng).ravel()
        feats.append(h / (h.sum() + 1e-8))
    feats.append(hsv.reshape(-1, 3).mean(0) / 255.0)                  # colour moments: mean ...
    feats.append(hsv.reshape(-1, 3).std(0) / 255.0)                   # ... and spread of H, S, V
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")      # 10 uniform patterns = texture signature
    h = np.bincount(lbp.astype(int).ravel(), minlength=10).astype(np.float32)
    feats.append(h / (h.sum() + 1e-8))
    return np.concatenate(feats).astype(np.float32)


def feature_matrix(paths, size=128):
    out = []
    for p in paths:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        out.append(extract_features(img, size))
    return np.stack(out)


def knn_baseline(X_train, y_train, X_test, k=5):
    """Standardise features, then k-NN. Returns predicted labels for X_test."""
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    clf.fit(X_train, y_train)
    return clf.predict(X_test)
