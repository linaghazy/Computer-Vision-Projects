"""A tiny image signal processor (ISP): black level -> demosaic -> white balance -> gamma.

Every stage is a separate, readable function so a visitor can step through the pipeline in the Gradio demo.
"""
from __future__ import annotations

import cv2
import numpy as np

BLACK, WHITE = 64, 1023          # 10-bit sensor: black level offset and saturation value
STAGES = ["0. RAW mosaic (what the sensor sees)", "1. + black level & normalise", "2. + demosaic",
          "3. + white balance", "4. + gamma = final display image"]


# ---------------------------------------------------------------- sensor simulation (to make demo RAW from any photo)
def simulate_raw(rgb_bgr_u8, sensor_gains=(0.55, 1.0, 0.70), noise=1.5, seed=0):
    """Photo -> RGGB Bayer RAW (10-bit). Real sensors see a green-heavy image (R,B filters pass less light)."""
    rng = np.random.default_rng(seed)
    lin = (rgb_bgr_u8.astype(np.float32) / 255.0) ** 2.2              # undo display gamma -> linear light
    b, g, r = lin[..., 0] * sensor_gains[2], lin[..., 1] * sensor_gains[1], lin[..., 2] * sensor_gains[0]
    h, w = lin.shape[:2]
    h, w = h - h % 2, w - w % 2
    mosaic = np.zeros((h, w), np.float32)
    mosaic[0::2, 0::2] = r[0:h:2, 0:w:2]                              # R G
    mosaic[0::2, 1::2] = g[0:h:2, 1:w:2]                              # G B
    mosaic[1::2, 0::2] = g[1:h:2, 0:w:2]
    mosaic[1::2, 1::2] = b[1:h:2, 1:w:2]
    raw = BLACK + mosaic * (WHITE - BLACK) + rng.normal(0, noise, mosaic.shape)
    return np.clip(raw, 0, WHITE).astype(np.uint16), np.dstack([b, g, r])[:h, :w]   # raw, true linear sensor image


def bayer_visual(raw):
    """Colourise the mosaic so the Bayer pattern is visible (R, G, B tinted pixels)."""
    n = np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)
    vis = np.zeros(raw.shape + (3,), np.float32)
    vis[0::2, 0::2, 2] = n[0::2, 0::2]
    vis[0::2, 1::2, 1] = n[0::2, 1::2]
    vis[1::2, 0::2, 1] = n[1::2, 0::2]
    vis[1::2, 1::2, 0] = n[1::2, 1::2]
    return (255 * np.clip(vis, 0, 1) ** (1 / 2.2)).astype(np.uint8)


# ---------------------------------------------------------------- the ISP stages
def black_level(raw):
    return np.clip((raw.astype(np.float32) - BLACK) / (WHITE - BLACK), 0, 1)


def demosaic_bilinear(m):
    """RGGB bilinear interpolation with two convolution kernels. Returns float BGR in [0, 1]."""
    R = np.zeros_like(m); G = np.zeros_like(m); B = np.zeros_like(m)
    R[0::2, 0::2] = m[0::2, 0::2]
    G[0::2, 1::2] = m[0::2, 1::2]; G[1::2, 0::2] = m[1::2, 0::2]
    B[1::2, 1::2] = m[1::2, 1::2]
    k_g = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], np.float32) / 4
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 4
    f = lambda ch, k: cv2.filter2D(ch, -1, k, borderType=cv2.BORDER_REFLECT)
    return np.dstack([f(B, k_rb), f(G, k_g), f(R, k_rb)])


def demosaic_nearest(m):
    """Cheapest demosaic: every 2x2 RGGB block becomes ONE colour (blocky, with colour fringes on edges)."""
    r = m[0::2, 0::2]
    g = (m[0::2, 1::2] + m[1::2, 0::2]) / 2
    b = m[1::2, 1::2]
    up = lambda a: cv2.resize(a, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.dstack([up(b), up(g), up(r)])


def white_balance_gray_world(bgr):
    means = bgr.reshape(-1, 3).mean(0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(bgr * gains, 0, 1), gains


def gamma(bgr, g=2.2):
    return (255 * np.clip(bgr, 0, 1) ** (1 / g)).astype(np.uint8)


def run_pipeline(raw, demosaic="bilinear", wb="gray-world", gains_rgb=(1.0, 1.0, 1.0), gamma_value=2.2):
    """Return the image after each stage (uint8 BGR) and the white-balance gains (B,G,R) used.

    demosaic: "bilinear" | "nearest";  wb: "none" | "gray-world" | "manual" (uses gains_rgb = (R, G, B)).
    Stages 1-3 are shown in LINEAR light (that is why they look dark - exactly what a real ISP has before
    the gamma curve); stage 4 applies gamma to make a display-ready image.
    """
    lin_mosaic = black_level(raw)
    s0 = bayer_visual(raw)
    s1 = cv2.cvtColor((255 * lin_mosaic).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    dem = demosaic_nearest(lin_mosaic) if demosaic == "nearest" else demosaic_bilinear(lin_mosaic)
    s2 = (255 * np.clip(dem, 0, 1)).astype(np.uint8)
    if wb == "gray-world":
        balanced, gains = white_balance_gray_world(dem)
    elif wb == "manual":
        r, g, b = gains_rgb
        gains = np.array([b, g, r], np.float32)
        balanced = np.clip(dem * gains, 0, 1)
    else:
        gains, balanced = np.ones(3, np.float32), dem
    s3 = (255 * np.clip(balanced, 0, 1)).astype(np.uint8)
    s4 = gamma(balanced, gamma_value)
    return [s0, s1, s2, s3, s4], gains


def psnr_float(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(1.0 / mse)
