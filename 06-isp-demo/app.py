"""Interactive ISP demo.  Run:  python 06-isp-demo/app.py   (or deploy this folder to Hugging Face Spaces).

Upload any photo -> it is converted to a simulated RGGB RAW -> drag the slider to watch each ISP stage,
and play with the demosaic method, white balance and gamma.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from common import synth  # noqa: E402
from isp import STAGES, run_pipeline, simulate_raw  # noqa: E402


def process(image, stage, demosaic, wb, r_gain, g_gain, b_gain, gamma_value):
    if image is None:
        image = cv2.cvtColor(synth.textured_scene(900, 600, seed=5), cv2.COLOR_BGR2RGB)
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if max(bgr.shape[:2]) > 1000:                                   # keep the demo snappy
        s = 1000 / max(bgr.shape[:2])
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    raw, _ = simulate_raw(bgr)
    stages, gains = run_pipeline(raw, demosaic.lower(), wb, (r_gain, g_gain, b_gain), gamma_value)
    i = int(stage)
    return cv2.cvtColor(stages[i], cv2.COLOR_BGR2RGB), f"**{STAGES[i]}**  \nWhite-balance gains (B,G,R): {np.round(gains, 2).tolist()}"


def build():
    with gr.Blocks(title="Build-your-own ISP") as demo:
        gr.Markdown("# Build-your-own ISP\nUpload a photo (or leave empty for a sample). It is turned into a simulated "
                    "Bayer RAW, then processed stage by stage: black level -> demosaic -> white balance -> gamma.\n\n"
                    "**Play with it:** switch the demosaic method (zoom in on edges!), try white balance off / manual, "
                    "and move the gamma slider to see why a gamma curve exists.")
        with gr.Row():
            inp = gr.Image(label="Photo (converted to simulated RAW)", type="numpy")
            out = gr.Image(label="ISP stage output")
        stage = gr.Slider(0, 4, value=4, step=1, label="Pipeline stage (0 = RAW mosaic ... 4 = final)")
        with gr.Row():
            demosaic = gr.Radio(["Bilinear", "Nearest"], value="Bilinear", label="Demosaic method")
            wb = gr.Radio(["none", "gray-world", "manual"], value="gray-world", label="White balance")
            gamma_value = gr.Slider(1.0, 3.0, value=2.2, step=0.1, label="Gamma")
        with gr.Row():
            r_gain = gr.Slider(0.5, 3.0, value=1.8, step=0.05, label="Manual R gain")
            g_gain = gr.Slider(0.5, 3.0, value=1.0, step=0.05, label="Manual G gain")
            b_gain = gr.Slider(0.5, 3.0, value=1.4, step=0.05, label="Manual B gain")
        info = gr.Markdown()
        controls = [inp, stage, demosaic, wb, r_gain, g_gain, b_gain, gamma_value]
        for c in controls:
            c.change(process, controls, [out, info])
        demo.load(process, controls, [out, info])
    return demo


if __name__ == "__main__":
    build().launch()
