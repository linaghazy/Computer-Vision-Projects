"""Crowd density demo.  Run:  python 10-crowd-density/app.py
Upload a crowd photo -> heat map + estimated count + SAFE / CAUTION / OVERCROWDED banner.
Method "learned" needs models/crowd_net.keras (made by the notebook); "classical" works immediately."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "src")]

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from crowd import add_banner, edge_density_map, edge_density_score, estimate, heat_overlay, level_from_count  # noqa: E402

_net = None


def _load_net():
    global _net
    if _net is None:
        import keras
        mp = HERE / "models" / "crowd_net.keras"
        if not mp.exists():
            raise gr.Error("Learned model not found. Run the notebook first, or use the classical method.")
        _net = keras.saving.load_model(mp)
    return _net


def analyse(image, method, caution_at, over_at):
    if image is None:
        return None, ""
    bgr = cv2.cvtColor(np.asarray(image).astype(np.uint8)[..., :3], cv2.COLOR_RGB2BGR)
    if method.startswith("learned"):
        count, heat = estimate(_load_net(), bgr)
        level, txt = level_from_count(count, (caution_at, over_at)), f"~{count:.0f} people"
    else:                                       # classical: relative score, scaled x1000 to share the sliders
        score = edge_density_score(bgr)
        level, txt = level_from_count(score * 1000, (caution_at, over_at)), f"texture score {score:.3f} (relative)"
        heat = edge_density_map(bgr)
    out = add_banner(heat_overlay(bgr, heat), txt, level)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB), f"**{level}** - {txt}"


with gr.Blocks(title="Crowd density estimator") as demo:
    gr.Markdown("# Crowd density estimator\nUpload a crowd photo. The heat map shows where people are packed; the banner is "
                "SAFE / CAUTION / OVERCROWDED according to the thresholds below (set them for your scene).")
    with gr.Row():
        inp = gr.Image(label="Crowd photo", type="numpy")
        out = gr.Image(label="Density heat map")
    method = gr.Radio(["classical (edge texture)", "learned (density network)"], value="classical (edge texture)", label="Method")
    with gr.Row():
        c1 = gr.Slider(10, 500, value=100, step=10, label="CAUTION from (people)")
        c2 = gr.Slider(50, 1500, value=250, step=10, label="OVERCROWDED from (people)")
    md = gr.Markdown()
    gr.Button("Analyse").click(analyse, [inp, method, c1, c2], [out, md])

if __name__ == "__main__":
    demo.launch()
