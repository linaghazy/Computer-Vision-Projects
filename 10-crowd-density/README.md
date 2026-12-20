# Crowd Density Estimator

Estimates how many people are in a photo, draws a **heat map** of where the crowd is, and shows a traffic-light level: SAFE / CAUTION / OVERCROWDED.

**Creative part - traffic-light banner on the heat map** (green / amber / red) so the result reads at a glance.

## Result

| Method | MAE (people) | Level accuracy |
|---|---|---|
| Classical (edge density) | **fill** | **fill** |
| Learned density network (MobileNetV2) | **fill** | **fill** |

*(Dataset: ShanghaiTech. The density map is built from head points, so its sum equals the true count.)*

## How it works
1. Turn head points into a smooth density map. 2. Baseline: edge density correlates with crowd size. 3. Network: MobileNetV2 features to a density map; sum = count.
4. Level thresholds come from the training counts. 5. `app.py`: upload an image, get count + heat map + banner.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `10-crowd-density/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then `python 10-crowd-density/app.py` after training.

## What I learned

*(Write 2-3 sentences in your own words.)*

## Built with

Python, TensorFlow/Keras, OpenCV, SciPy, Gradio.

## Where it breaks
- Very dense crowds and small, distant heads are under-counted.
- Thresholds are relative to the dataset, not official safety limits - this is not a safety tool.
