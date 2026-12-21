"""Makes generated sample 'phone photos' of a page and runs the same scanner steps as the notebook on them.
Run from the repo root:  python samples/make_samples.py
These photos are GENERATED (not real camera photos), so there is no personal data in them."""
import sys, pathlib
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import synth

def order_points(points):
    points = points.reshape(4, 2).astype("float32"); o = np.zeros((4, 2), "float32")
    s = points.sum(axis=1); o[0] = points[np.argmin(s)]; o[2] = points[np.argmax(s)]
    d = np.diff(points, axis=1); o[1] = points[np.argmin(d)]; o[3] = points[np.argmax(d)]
    return o

def scan_document(image):
    scale = 800 / image.shape[0]
    resized = cv2.resize(image, None, fx=scale, fy=scale)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    doc = None
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            doc = approx; break
    if doc is None:
        return None
    tl, tr, br, bl = order_points(doc.reshape(4, 2) / scale)
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))); h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], "float32")
    warped = cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], "float32"), dst), (w, h))
    return cv2.adaptiveThreshold(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)

if __name__ == "__main__":
    out = pathlib.Path(__file__).parent; ok = 0; rows = []
    for seed in range(5):
        photo = synth.synth_document_photo(seed=seed)[0]
        cv2.imwrite(str(out / f"photo_{seed + 1}.jpg"), photo)
        scan = scan_document(photo)
        if scan is None:
            print(f"photo_{seed + 1}: corners NOT found"); continue
        ok += 1; cv2.imwrite(str(out / f"scan_{seed + 1}.png"), scan); rows.append((photo, scan))
        print(f"photo_{seed + 1}: scanned")
    print(f"{ok} of 5 generated photos scanned")
    fig, ax = plt.subplots(len(rows[:3]), 2, figsize=(7, 4.2 * len(rows[:3])))
    for i, (p, s) in enumerate(rows[:3]):
        ax[i, 0].imshow(p[..., ::-1]); ax[i, 0].set_title("generated photo"); ax[i, 1].imshow(s, cmap="gray"); ax[i, 1].set_title("scanned result")
        ax[i, 0].axis("off"); ax[i, 1].axis("off")
    plt.tight_layout(); plt.savefig(out / "before_after.png", dpi=100)
