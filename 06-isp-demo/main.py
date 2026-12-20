"""Mini-ISP CLI.

  python 06-isp-demo/main.py --demo
  python 06-isp-demo/main.py --input photo.jpg --stage 4 --output out.png     (photo is converted to simulated RAW)
  python 06-isp-demo/app.py                                                    (interactive Gradio demo)
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import synth  # noqa: E402
from common.utils import label, load_image, psnr, save_gif, save_image  # noqa: E402
from isp import STAGES, black_level, demosaic_bilinear, demosaic_nearest, psnr_float, run_pipeline, simulate_raw  # noqa: E402


def demo():
    scene = synth.textured_scene(w=900, h=600, seed=5)
    raw, true_lin = simulate_raw(scene)
    stages, gains = run_pipeline(raw)
    lin = black_level(raw)
    print(f"demosaic PSNR (linear domain, vs the true sensor image): bilinear {psnr_float(demosaic_bilinear(lin), true_lin):.2f} dB | "
          f"nearest {psnr_float(demosaic_nearest(lin), true_lin):.2f} dB")
    print(f"end-to-end PSNR of the final 8-bit image vs the ORIGINAL photo: "
          f"{psnr(stages[4], scene[:stages[4].shape[0], :stages[4].shape[1]]):.2f} dB | "
          f"gray-world gains (B,G,R) = {np.round(gains, 2).tolist()}")
    for i, s in enumerate(stages):
        save_image(HERE / "results" / f"stage_{i}.png", s)
    save_image(HERE / "results" / "pipeline_strip.png", np.hstack([cv2.resize(s, (300, 200)) for s in stages]))
    save_gif([label(s, STAGES[i]) for i, s in enumerate(stages)], HERE / "demo.gif", fps=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--stage", type=int, default=4)
    ap.add_argument("--output", default="isp_out.png")
    a = ap.parse_args()
    if a.demo:
        demo()
    elif a.input:
        raw, _ = simulate_raw(load_image(a.input))
        save_image(a.output, run_pipeline(raw)[0][a.stage])
        print("saved", a.output, "-", STAGES[a.stage])
    else:
        ap.print_help()
