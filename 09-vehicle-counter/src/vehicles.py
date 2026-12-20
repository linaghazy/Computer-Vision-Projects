"""Cairo-junction vehicle counter.

Pipeline: MOG2 background subtraction -> morphological clean-up -> contours = vehicles -> centroid tracker ->
line-crossing counter -> classifier (size rules baseline, or a transfer-learned CNN on the vehicle crops).
Creative extra: a "where did the traffic go" trail heat map.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["motorcycle", "car", "truck", "bus"]
COLORS = {"motorcycle": (0, 200, 255), "car": (80, 220, 80), "truck": (255, 140, 40), "bus": (60, 60, 240),
          "vehicle": (200, 200, 200)}


# ------------------------------------------------------------------ detection
class VehicleDetector:
    """Moving-object detector. Shadow pixels (MOG2 marks them grey = 127) are thrown away."""

    def __init__(self, history=300, var_threshold=25, min_area=250, learning_rate=0.0005, close_size=21):
        self.bg = cv2.createBackgroundSubtractorMOG2(history, var_threshold, detectShadows=True)
        self.min_area, self.learning_rate = min_area, learning_rate      # slow learning: slow/long vehicles stay foreground
        self.k_open = np.ones((3, 3), np.uint8)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))   # bridges gaps inside one vehicle

    def mask(self, frame):
        m = self.bg.apply(frame, learningRate=self.learning_rate)
        m = ((m == 255) * 255).astype(np.uint8)
        m = cv2.medianBlur(m, 5)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k_open)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_close)

    def detect(self, frame):
        m = self.mask(frame)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= self.min_area], m


# ------------------------------------------------------------------ tracking
class Track:
    def __init__(self, tid, box):
        self.id, self.box, self.missed = tid, box, 0
        self.centroids = [self.centre(box)]
        self.max_area = box[2] * box[3]
        self.counted = False
        self.label = None

    @staticmethod
    def centre(b):
        return (b[0] + b[2] / 2.0, b[1] + b[3] / 2.0)

    def predicted(self):
        if len(self.centroids) >= 2:
            (x0, y0), (x1, y1) = self.centroids[-2], self.centroids[-1]
            return (x1 + (x1 - x0), y1 + (y1 - y0))
        return self.centroids[-1]


class CentroidTracker:
    """Greedy nearest-neighbour tracker using each track's predicted position (constant-velocity guess)."""

    def __init__(self, max_dist=80, max_missed=8):
        self.max_dist, self.max_missed, self.tracks, self.next_id = max_dist, max_missed, {}, 1

    def update(self, boxes):
        cents = [Track.centre(b) for b in boxes]
        pairs = []
        for tid, t in self.tracks.items():
            px, py = t.predicted()
            for j, c in enumerate(cents):
                d = np.hypot(px - c[0], py - c[1])
                if d < self.max_dist:
                    pairs.append((d, tid, j))
        used_t, used_d = set(), set()
        for d, tid, j in sorted(pairs):                      # closest pairs first
            if tid in used_t or j in used_d:
                continue
            t = self.tracks[tid]
            t.box, t.missed = boxes[j], 0
            t.centroids.append(cents[j])
            t.max_area = max(t.max_area, boxes[j][2] * boxes[j][3])
            used_t.add(tid)
            used_d.add(j)
        for tid in list(self.tracks):                        # existing tracks with no detection this frame
            if tid not in used_t:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]
        for j, b in enumerate(boxes):                        # detections nobody claimed start new tracks
            if j not in used_d:
                self.tracks[self.next_id] = Track(self.next_id, b)
                self.next_id += 1
        return self.tracks


# ------------------------------------------------------------------ classifiers
class SizeClassifier:
    """Baseline: classify by the largest box area the track reached. Area thresholds are for a 640-px-wide frame and
    are scaled to the real frame width. CALIBRATE them for your camera - perspective makes size rules crude."""

    def __init__(self, area_bins=(1200, 3600, 5800), ref_width=640):
        self.area_bins, self.ref_width = area_bins, ref_width

    def classify(self, track, frame):
        scale = (frame.shape[1] / self.ref_width) ** 2
        a = track.max_area / scale
        for name, hi in zip(CLASSES, self.area_bins):
            if a < hi:
                return name
        return CLASSES[-1]


class KerasCropClassifier:
    """Transfer-learned CNN (MobileNetV2 head trained on your sorted vehicle crops)."""

    def __init__(self, model_path, classes_path=None):
        import keras
        self.model = keras.saving.load_model(model_path)
        self.classes = json.loads(Path(classes_path).read_text(encoding="utf-8")) if classes_path else CLASSES
        self.size = self.model.input_shape[1:3]

    def classify(self, track, frame):
        x, y, w, h = track.box
        m = int(0.1 * max(w, h))
        crop = frame[max(0, y - m):y + h + m, max(0, x - m):x + w + m]
        if crop.size == 0:
            return "vehicle"
        rgb = cv2.cvtColor(cv2.resize(crop, self.size[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        p = self.model.predict(rgb[None].astype("float32"), verbose=0)[0]
        return self.classes[int(np.argmax(p))]


# ------------------------------------------------------------------ the whole pipeline
def read_video(path, max_frames=None, resize_width=None):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, f = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        if resize_width and f.shape[1] != resize_width:
            f = cv2.resize(f, (resize_width, int(f.shape[0] * resize_width / f.shape[1])))
        yield f
        n += 1
    cap.release()


def _draw(frame, tracks, line_y, counts, flash, active_ids):
    out = frame.copy()
    cv2.line(out, (0, line_y), (out.shape[1], line_y), (0, 255, 255) if flash else (0, 200, 0), 3 if flash else 2)
    for tid in active_ids:
        t = tracks[tid]
        x, y, w, h = t.box
        col = COLORS.get(t.label or "vehicle")
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        cv2.putText(out, f"{t.label or '?'} #{tid}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    panel_h = 22 + 20 * (len(counts) + 1)
    cv2.rectangle(out, (0, 0), (170, panel_h), (0, 0, 0), -1)
    cv2.putText(out, f"TOTAL: {sum(counts.values())}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    for i, (k, v) in enumerate(counts.items()):
        cv2.putText(out, f"{k}: {v}", (8, 42 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS.get(k, (255, 255, 255)), 1, cv2.LINE_AA)
    return out


def process_video(frames, line_y, classifier=None, out_path=None, fps=25, crops_dir=None, preview_every=40,
                  detector=None, tracker=None, warmup=15):
    """Run detection -> tracking -> counting over an iterable of BGR frames.

    Returns dict: counts (per class), total, events [{frame, id, label, direction}], heat (float map of vehicle
    positions), previews (annotated frames sampled for notebooks/READMEs), n_frames.
    """
    detector = detector or VehicleDetector()
    tracker = tracker or CentroidTracker()
    classifier = classifier or SizeClassifier()
    counts = defaultdict(int)
    events, previews, writer, heat, last_cross = [], [], None, None, -999
    if crops_dir:
        Path(crops_dir, "unlabeled").mkdir(parents=True, exist_ok=True)
    n = 0
    for n, frame in enumerate(frames):
        if heat is None:
            heat = np.zeros(frame.shape[:2], np.float32)
        boxes, _ = detector.detect(frame)
        if n < warmup:                                  # let the background model settle before trusting detections
            boxes = []
        tracks = tracker.update(boxes)
        active = [tid for tid, t in tracks.items() if t.missed == 0]
        for tid in active:
            t = tracks[tid]
            cx, cy = t.centroids[-1]
            if 0 <= int(cy) < heat.shape[0] and 0 <= int(cx) < heat.shape[1]:
                heat[int(cy), int(cx)] += 1
            if len(t.centroids) >= 2 and not t.counted:
                y0, y1 = t.centroids[-2][1], t.centroids[-1][1]
                if (y0 < line_y <= y1) or (y0 > line_y >= y1):
                    t.counted = True
                    t.label = classifier.classify(t, frame)
                    counts[t.label] += 1
                    last_cross = n
                    events.append({"frame": n, "id": tid, "label": t.label, "direction": "down" if y1 > y0 else "up"})
                    if crops_dir:
                        x, y, w, h = t.box
                        crop = frame[max(0, y):y + h, max(0, x):x + w]
                        if crop.size:
                            cv2.imwrite(str(Path(crops_dir, "unlabeled", f"track{tid:04d}_f{n:05d}.jpg")), crop)
        ann = _draw(frame, tracks, line_y, dict(sorted(counts.items())), n - last_cross < 6, active)
        if out_path:
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ann.shape[1], ann.shape[0]))
            writer.write(ann)
        if n % preview_every == 0:
            previews.append(ann)
    if writer:
        writer.release()
    return {"counts": dict(counts), "total": int(sum(counts.values())), "events": events, "heat": heat,
            "previews": previews, "n_frames": n + 1, "fps": fps}


def trail_heatmap(heat, background, alpha=0.6, sigma=9):
    """Creative extra: blur the accumulated vehicle positions and lay them over a frame (hot = busy road area)."""
    h = cv2.GaussianBlur(heat, (0, 0), sigma)
    h = h / (h.max() + 1e-6)
    col = cv2.applyColorMap((np.sqrt(h) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    mask = (h > 0.02)[..., None]
    return np.where(mask, (background * (1 - alpha) + col * alpha).astype(np.uint8), background)


def counts_per_interval(events, fps, interval_s=5.0):
    """Vehicles per interval (for a traffic-flow chart): returns (interval start times in s, counts)."""
    if not events:
        return [], []
    last = max(e["frame"] for e in events) / fps
    bins = np.arange(0, last + interval_s, interval_s)
    c, _ = np.histogram([e["frame"] / fps for e in events], bins=np.append(bins, bins[-1] + interval_s))
    return bins.tolist(), c.tolist()


def to_browser_mp4(src, dst=None):
    """Re-encode to H.264 so the video plays inside a Colab/Jupyter notebook (needs ffmpeg, present in Colab)."""
    import shutil
    import subprocess
    if shutil.which("ffmpeg") is None:
        return str(src)
    dst = dst or str(Path(src).with_name(Path(src).stem + "_h264.mp4"))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", dst],
                   check=True)
    return dst


def contact_sheet(paths, cols=10, tile=96):
    """Numbered thumbnail grid of crops - look at it, then type one letter per crop to label them."""
    tiles = []
    for i, p in enumerate(paths):
        im = cv2.imread(str(p))
        im = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_AREA) if im is not None else np.zeros((tile, tile, 3), np.uint8)
        cv2.putText(im, str(i), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % cols:
        tiles.append(np.zeros((tile, tile, 3), np.uint8))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def label_crops_from_string(paths, letters, out_dir):
    """letters: one character per crop - m=motorcycle, c=car, t=truck, b=bus, x=skip. Copies crops into out_dir/<class>/."""
    import shutil
    names = {"m": "motorcycle", "c": "car", "t": "truck", "b": "bus"}
    letters = letters.strip().lower().replace(" ", "")
    if len(letters) != len(paths):
        raise ValueError(f"You typed {len(letters)} letters for {len(paths)} crops.")
    n = 0
    for p, ch in zip(paths, letters):
        if ch in names:
            d = Path(out_dir) / names[ch]
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy(p, d / Path(p).name)
            n += 1
    return n
