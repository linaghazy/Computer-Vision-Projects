"""Synthetic test-data generators.

These exist so every project runs end-to-end on a fresh clone with no downloads, and so
metrics can be computed against exact ground truth. Replace them with your OWN photos
(put them in each project's data/ folder) for the final portfolio numbers.
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import order_corners


def _rng(seed):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ generic
def textured_scene(w=1800, h=600, seed=0) -> np.ndarray:
    """A feature-rich synthetic 'landscape' (shapes, text, noise) for stitching / ISP demos."""
    rng = _rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    sky = np.stack([200 - 90 * yy / h, 170 - 50 * yy / h, 110 + 20 * np.sin(xx / 300.0)], -1)
    img = np.clip(sky, 0, 255).astype(np.uint8)
    for _ in range(260):
        c = tuple(int(v) for v in rng.integers(20, 235, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        k = rng.integers(0, 3)
        if k == 0:
            cv2.circle(img, (x, y), int(rng.integers(6, 40)), c, -1, cv2.LINE_AA)
        elif k == 1:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 70)), y + int(rng.integers(10, 70))), c, -1)
        else:
            pts = rng.integers(-35, 35, (3, 2)) + [x, y]
            cv2.fillConvexPoly(img, pts.astype(np.int32), c, cv2.LINE_AA)
    for _ in range(40):
        cv2.putText(img, str(rng.integers(100, 999)), (int(rng.integers(0, w - 80)), int(rng.integers(20, h - 10))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _wood_background(W, H, seed=0, base=(55, 85, 130)):
    rng = _rng(seed)
    bg = np.empty((H, W, 3), np.float32)
    bg[:] = base
    stripes = np.sin(np.arange(H)[:, None] / 7.0 + rng.uniform(0, 6)) * 8
    bg += stripes[..., None]
    bg += rng.normal(0, 5, bg.shape)
    return np.clip(bg, 0, 255).astype(np.uint8)


def perspective_photo(flat, photo_size, quad, seed=0, bg=None, shadow=True, light_gradient=0.25):
    """Place a flat image into a 'photo' at the quadrilateral `quad` (TL,TR,BR,BL order)."""
    W, H = photo_size
    h, w = flat.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, np.float32(quad))
    warped = cv2.warpPerspective(flat, M, (W, H), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0).astype(np.float32)[..., None] / 255.0
    bgimg = _wood_background(W, H, seed) if bg is None else bg.copy()
    if shadow:
        sh = cv2.GaussianBlur(np.roll(alpha[..., 0], (10, 14), (0, 1)), (0, 0), 9)
        bgimg = (bgimg * (1 - 0.45 * sh[..., None])).astype(np.uint8)
    out = warped * alpha + bgimg * (1 - alpha)
    if light_gradient:
        g = 1 - light_gradient * (np.arange(W)[None, :] / W)
        out = out * g[..., None]
    return np.clip(out, 0, 255).astype(np.uint8), M


# ------------------------------------------------------------------ 01 / 09 documents
def make_text_page(w=620, h=860, seed=0):
    rng = _rng(seed)
    page = np.full((h, w, 3), 250, np.uint8)
    cv2.putText(page, "CSE381 Lecture Notes", (40, 70), cv2.FONT_HERSHEY_DUPLEX, 1.3, (30, 30, 30), 2, cv2.LINE_AA)
    words = ["homography", "canny", "hough", "ransac", "sift", "kernel", "pyramid", "gradient", "corner", "edge",
             "camera", "pixel"]
    y = 130
    while y < h - 60:
        line = " ".join(rng.choice(words, size=int(rng.integers(3, 6))))
        cv2.putText(page, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 1, cv2.LINE_AA)
        y += 34
    return page


def synth_document_photo(seed=0, photo_size=(720, 960)):
    """Return (photo, gt_corners TL-TR-BR-BL, flat_page)."""
    rng = _rng(seed)
    page = make_text_page(seed=seed)
    base = np.float32([[140, 120], [580, 100], [610, 840], [110, 860]])
    quad = base + rng.uniform(-35, 35, (4, 2)).astype(np.float32)
    photo, _ = perspective_photo(page, photo_size, quad, seed=seed)
    return photo, order_corners(quad), page


# ------------------------------------------------------------------ 02 lanes
def synth_lane_video(n=60, size=(640, 360), night=False, seed=0):
    """Dashcam-style frames + ground-truth bottom x of the left/right lane lines."""
    W, H = size
    rng = _rng(seed)
    vp = (W // 2, int(H * 0.42))
    frames, gt = [], []
    for t in range(n):
        off = 40 * np.sin(2 * np.pi * t / n)
        img = np.zeros((H, W, 3), np.uint8)
        img[:vp[1]] = (200, 170, 120)                       # sky
        img[vp[1]:] = (95, 95, 95)                          # road
        # roadside grass
        for sgn in (-1, 1):
            poly = np.array([[W // 2, vp[1]], [W // 2 + sgn * W, vp[1]], [W // 2 + sgn * W, H], [W // 2 + sgn * 330, H]])
            cv2.fillConvexPoly(img, poly.astype(np.int32), (60, 110, 60))
        xl, xr = 130 + off, 510 + off
        ytop = vp[1] + 18

        def line_x(xb, y):
            return xb + (vp[0] - xb) * (H - 1 - y) / (H - 1 - vp[1])

        cv2.line(img, (int(xl), H - 1), (int(line_x(xl, ytop)), ytop), (240, 240, 240), 5, cv2.LINE_AA)
        # dashed right line
        ys = np.linspace(H - 1, ytop, 14)
        for i in range(0, 13, 2):
            j = i + (t % 2)
            if j + 1 < len(ys):
                cv2.line(img, (int(line_x(xr, ys[j])), int(ys[j])), (int(line_x(xr, ys[j + 1])), int(ys[j + 1])),
                         (240, 240, 240), 5, cv2.LINE_AA)
        # a distractor car in the lane
        cx = int((xl + xr) / 2 + rng.normal(0, 2))
        cv2.rectangle(img, (cx - 22, vp[1] + 40), (cx + 22, vp[1] + 62), (30, 30, 150), -1)
        if night:
            img = (img * 0.28).astype(np.float32)
            img += rng.normal(0, 7, img.shape)
            img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
        frames.append(img)
        gt.append((xl, xr))
    return frames, np.array(gt, np.float32)


# ------------------------------------------------------------------ 03 panorama
def synth_panorama_photos(n=3, seed=1, size=(800, 560), step=500):
    scene = textured_scene(w=step * (n - 1) + size[0] + 40, h=size[1] + 40, seed=seed)
    rng = _rng(seed)
    photos = []
    for i in range(n):
        x0 = i * step
        crop = scene[20:20 + size[1], x0:x0 + size[0]].copy()
        ang, sc = rng.uniform(-1.5, 1.5), rng.uniform(0.98, 1.02)
        M = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), ang, sc)
        crop = cv2.warpAffine(crop, M, size, borderMode=cv2.BORDER_REFLECT)
        crop = np.clip(crop.astype(np.float32) * rng.uniform(0.9, 1.1), 0, 255).astype(np.uint8)
        photos.append(crop)
    return photos


# ------------------------------------------------------------------ 04 coins
def synth_coins(diam_mm: dict, counts: dict, px_per_mm=6.0, size=(1000, 700), seed=0):
    """Overhead photo of coins. A '1 EGP'-style reference coin is always placed at the far left."""
    rng = _rng(seed)
    W, H = size
    img = np.full((H, W, 3), 48, np.uint8)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    coins = []
    colors = {"gold": (70, 175, 215), "silver": (205, 205, 210)}
    order = [("ref", "1 EGP")] + [("c", k) for k, c in counts.items() for _ in range(c)]
    for kind, name in order:
        r = diam_mm[name] * px_per_mm / 2
        for _ in range(500):
            if kind == "ref":
                x, y = 40 + r, H / 2
            else:
                x, y = rng.uniform(150 + r, W - r - 20), rng.uniform(r + 20, H - r - 20)
            if all(np.hypot(x - cx, y - cy) > r + cr + 14 for cx, cy, cr, _ in coins):
                break
        coins.append((x, y, r, name))
        col = colors["gold"] if name in ("1 EGP",) else colors["silver"]
        cv2.circle(img, (int(x), int(y)), int(round(r)), col, -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), int(r * 0.78), tuple(int(c * 0.88) for c in col), 3, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), int(round(r)), tuple(int(c * 0.6) for c in col), 2, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, coins


# ------------------------------------------------------------------ 06 court
def court_template(w=800, h=400):
    """Top-down futsal-style court template: returns image with line markings (white on green)."""
    t = np.full((h, w, 3), (60, 130, 60), np.uint8)
    wh = (245, 245, 245)
    cv2.rectangle(t, (3, 3), (w - 4, h - 4), wh, 6)
    cv2.line(t, (w // 2, 3), (w // 2, h - 4), wh, 6)
    cv2.circle(t, (w // 2, h // 2), int(h * 0.15), wh, 6, cv2.LINE_AA)
    for cx, a0 in ((3, -90), (w - 4, 90)):
        cv2.ellipse(t, (cx, h // 2), (int(h * 0.3), int(h * 0.3)), 0, a0, a0 + 180, wh, 6, cv2.LINE_AA)
    return t


def synth_court_photo(seed=0, photo_size=(960, 540)):
    """Return (photo, gt_court_corners in photo coords TL,TR,BR,BL, template, H_template->photo)."""
    rng = _rng(seed)
    tpl = court_template()
    pad = 60
    padded = cv2.copyMakeBorder(tpl, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(70, 70, 70))
    quad = np.float32([[190, 140], [790, 130], [930, 500], [50, 510]]) + rng.uniform(-12, 12, (4, 2)).astype(np.float32)
    photo, M = perspective_photo(padded, photo_size, quad, shadow=False, light_gradient=0.1,
                                 bg=np.full((photo_size[1], photo_size[0], 3), 45, np.uint8))
    th, tw = tpl.shape[:2]
    corners_t = np.float32([[3, 3], [tw - 4, 3], [tw - 4, th - 4], [3, th - 4]]).reshape(-1, 1, 2) + pad
    gt = cv2.perspectiveTransform(corners_t, M).reshape(4, 2)
    Hfull = M @ np.array([[1, 0, pad], [0, 1, pad], [0, 0, 1]], dtype=np.float64)
    return photo, order_corners(gt), tpl, Hfull


# ------------------------------------------------------------------ 08 fruit
def synth_fruit_photo(seed=0, px_per_mm=3.2, size=(1000, 700)):
    """Produce on a plain surface next to an ISO ID-1 (85.6 x 53.98 mm) reference card."""
    rng = _rng(seed)
    W, H = size
    img = np.full((H, W, 3), 225, np.uint8)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    cw, ch = int(85.6 * px_per_mm), int(53.98 * px_per_mm)
    cv2.rectangle(img, (50, 50), (50 + cw, 50 + ch), (120, 60, 30), -1)
    cv2.putText(img, "REF CARD", (50 + cw // 6, 50 + ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    items = []
    spots = [(180, 420), (430, 430), (690, 440), (560, 190), (830, 230), (900, 540)]
    for i, (cx, cy) in enumerate(spots):
        if i % 2 == 0:   # date-like ellipse
            maj, mnr = rng.uniform(30, 42), rng.uniform(17, 24)
            col = (25, 45, 85)
        else:            # tomato-like
            maj = mnr = rng.uniform(45, 62)
            col = (40, 40, 200)
        ang = rng.uniform(0, 180)
        cv2.ellipse(img, (cx, cy), (int(maj * px_per_mm / 2), int(mnr * px_per_mm / 2)), ang, 0, 360, col, -1, cv2.LINE_AA)
        items.append((max(maj, mnr), min(maj, mnr), cx, cy))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img, items


# ------------------------------------------------------------------ 09 ID card
def make_id_card(seed=0, w=856, h=540):
    rng = _rng(seed)
    card = np.full((h, w, 3), 245, np.uint8)
    cv2.rectangle(card, (0, 0), (w, 90), (110, 60, 20), -1)
    cv2.putText(card, "PILGRIM ID CARD", (30, 60), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(card, (40, 130), (240, 380), (180, 170, 160), -1)
    cv2.putText(card, "PHOTO", (85, 265), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (90, 90, 90), 2, cv2.LINE_AA)
    num = "".join(str(d) for d in rng.integers(0, 10, 10))
    rows = [("NAME: LINA W. ELGHAZY", 190), ("GROUP: HJ-" + num[:4], 250), ("ID NO: " + num, 310),
            ("TENT: B-" + num[4:7], 370)]
    for text, y in rows:
        cv2.putText(card, text, (280, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (25, 25, 25), 2, cv2.LINE_AA)
    cv2.putText(card, "VALID 2026", (280, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2, cv2.LINE_AA)
    return card, [r[0] for r in rows] + ["VALID 2026"]


def synth_id_photo(seed=0, photo_size=(900, 700)):
    """ID card photographed under harsh sun: hard shadow band, blown highlight, warm colour cast."""
    rng = _rng(seed)
    card, lines = make_id_card(seed)
    quad = np.float32([[150, 140], [760, 110], [800, 560], [110, 590]]) + rng.uniform(-20, 20, (4, 2)).astype(np.float32)
    bg = np.full((photo_size[1], photo_size[0], 3), (120, 150, 175), np.uint8)
    photo, _ = perspective_photo(card, photo_size, quad, bg=bg, shadow=False, light_gradient=0)
    H, W = photo.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    shadow = 1 / (1 + np.exp(-(xx - (0.48 * W + 0.2 * yy)) / 12.0))       # hard diagonal shadow edge
    gain = 0.30 + 0.95 * shadow
    hot = 1 + 1.4 * np.exp(-(((xx - 0.78 * W) ** 2 + (yy - 0.28 * H) ** 2) / (2 * 90.0 ** 2)))
    out = photo.astype(np.float32) * (gain * hot)[..., None]
    out *= np.array([0.72, 0.95, 1.20], np.float32)                          # BGR warm cast
    out += rng.normal(0, 3, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8), order_corners(quad), card, lines


# ------------------------------------------------------------------ 10 HDR
def synth_hdr_radiance(w=900, h=600, seed=0):
    """A high-dynamic-range scene: dark interior (left) + blindingly bright outdoors with a sun (right)."""
    rng = _rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 6)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    rad = np.zeros((h, w, 3), np.float32)
    indoor = xx < w * 0.52
    rad[indoor] = (0.015 + 0.10 * tex[indoor])[:, None] * np.array([1.0, 0.9, 0.7], np.float32)
    sky = (6 + 60 * (1 - yy / h) + 40 * tex)
    rad[~indoor] = sky[~indoor][:, None] * np.array([1.0, 0.85, 0.65], np.float32)   # BGR: blue sky
    sun = np.exp(-(((xx - 0.80 * w) ** 2 + (yy - 0.22 * h) ** 2) / (2 * 28.0 ** 2)))
    rad += (900 * sun)[..., None]
    # furniture silhouettes inside, with a little detail only visible in long exposures
    for x0 in (60, 200, 330):
        cv2.rectangle(rad, (x0, 330), (x0 + 90, 560), (0.004, 0.004, 0.004), -1)
        cv2.rectangle(rad, (x0 + 10, 340), (x0 + 80, 380), (0.03, 0.025, 0.02), -1)
    cv2.rectangle(rad, (int(w * 0.52) - 8, 0), (int(w * 0.52) + 8, h), (0.01, 0.01, 0.01), -1)  # window frame
    return rad


def simulate_exposures(rad, times=(0.0005, 0.006, 0.07, 0.8), seed=0):
    rng = _rng(seed)
    imgs = []
    for t in times:
        lin = np.clip(rad * t + rng.normal(0, 0.002, rad.shape), 0, 1)
        imgs.append((255 * lin ** (1 / 2.2)).astype(np.uint8))
    return imgs, list(times)


# ------------------------------------------------------------------ traffic video (vehicle counter)
VEHICLE_SIZES = {"motorcycle": (14, 28), "car": (36, 66), "truck": (46, 104), "bus": (52, 132)}   # (width, length) px


def synth_traffic_video(n_frames=520, size=(640, 360), seed=0, per_lane=7):
    """Top-down-ish traffic clip: vehicles drive downwards through 3 lanes (constant speed per lane, no overtaking).

    Returns (frames, line_y, truth) where truth = number of vehicles of each class whose centre crosses the counting
    line (a horizontal line at 60% of the height) during the clip.
    """
    rng = _rng(seed)
    W, H = size
    line_y = int(H * 0.6)
    lanes = [W * 0.30, W * 0.50, W * 0.70]
    lane_speed = [2.6, 3.0, 3.4]
    road = np.full((H, W, 3), (70, 70, 70), np.uint8)
    road[:, : int(W * 0.18)] = (60, 110, 60)
    road[:, int(W * 0.82):] = (60, 110, 60)
    for lx in (W * 0.40, W * 0.60):
        for y in range(0, H, 40):
            cv2.line(road, (int(lx), y), (int(lx), y + 20), (210, 210, 210), 2)
    classes = list(VEHICLE_SIZES)
    probs = np.array([0.15, 0.5, 0.2, 0.15])
    vehicles = []
    for li, lx in enumerate(lanes):
        y = -20.0
        for _ in range(per_lane):
            cls = classes[rng.choice(4, p=probs)]
            w, l = VEHICLE_SIZES[cls]
            y -= l + rng.uniform(70, 170)
            vehicles.append({"cls": cls, "w": w, "l": l, "x": lx + rng.normal(0, 2), "y": y, "v": lane_speed[li],
                             "color": tuple(int(c) for c in rng.integers(40, 230, 3))})
    frames, truth = [], {c: 0 for c in classes}
    crossed = set()
    for t in range(n_frames):
        f = road.copy()
        for k, v in enumerate(vehicles):
            v["y"] += v["v"]
            if k not in crossed and v["y"] + v["l"] / 2 >= line_y:
                crossed.add(k)
                truth[v["cls"]] += 1
            if -v["l"] < v["y"] < H:
                x0, y0 = int(v["x"] - v["w"] / 2), int(v["y"])
                cv2.rectangle(f, (x0, y0), (x0 + v["w"], y0 + v["l"]), v["color"], -1)
                cv2.rectangle(f, (x0 + 2, y0 + 4), (x0 + v["w"] - 2, y0 + min(14, v["l"] // 3)), (30, 30, 30), -1)
        frames.append(np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8))
    return frames, line_y, truth
