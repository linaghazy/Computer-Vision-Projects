# Build-Your-Own Image Signal Processor (ISP)

A tiny camera pipeline written from scratch: it turns a raw Bayer sensor image into a normal photo in five visible stages
(black level, demosaic, white balance, gamma) so you can see what every step of a phone camera does.

![demo](demo.gif)

**Creative part - live controls:** a Gradio app lets you pick the stage, switch demosaic method, switch white balance
(none / gray-world / manual R-G-B gains) and slide the gamma, and watch the picture change instantly.

## The interactive app (screenshots from Colab)

![app](results/app_screenshot_1.png)
![controls](results/app_screenshot_2.png)

## Result

On a synthetic test scene (so the true answer is known): bilinear demosaic **29.6 dB PSNR vs 25.9 dB for nearest-neighbour**;
the full pipeline reaches 21.4 dB against the original photo. *The demo scene is synthetic - replace `demo.gif` and `results/` with your own photo if you have one.*

## How it works

1. **Simulate RAW** (RGGB Bayer mosaic + black level + noise) from any photo, or load a real RAW.
2. **Black-level subtraction** 3. **Demosaic** (bilinear or nearest) 4. **White balance** (gray-world or manual gains) 5. **Gamma**.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `06-isp-demo/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. CPU runtime is enough.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then `python 06-isp-demo/main.py --demo` or `python 06-isp-demo/app.py` (interactive).

## What I learned

I learned that a camera image goes through many small steps before it looks like a photo, and each step can lose some quality. Bilinear demosaicing gave 29.61 dB against 25.85 dB for the simple nearest method, so the choice of method really shows in the numbers. The full pipeline ended lower (21.37 dB) because the errors add up along the way.

## Built with

Python, NumPy, OpenCV, Gradio.

## Where it breaks
- Bilinear demosaic blurs fine edges and shows colour fringes on sharp detail.
- Gray-world white balance fails on scenes dominated by one colour.
