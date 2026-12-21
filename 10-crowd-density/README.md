# Crowd Density Estimator

Estimates how many people are in a photo, draws a **heat map** of where the crowd is, and shows a traffic-light level: SAFE / CAUTION / OVERCROWDED.

**Creative part - traffic-light banner on the heat map** (green / amber / red) so the result reads at a glance.

## Result

ShanghaiTech **Part B** (street scenes): 400 training images, 316 test images, 9 to 539 people per image (mean 123). Levels come from the training counts: SAFE below 65 people, CAUTION 65 to 138, OVERCROWDED above 138.

| Method | How good is the count? | Level accuracy (3 levels) |
|---|---|---|
| Classical (edge density, no training) | not a count: correlation with the true count r = 0.59 (Spearman 0.70) | **62.7%** |
| Learned density network (MobileNetV2) | **MAE 19.6 people** (mean true count 124) | **83.2%** |

![heat maps](results/heatmaps.png)

**How to read this honestly.**
- The learned network clearly beats the classical baseline on the same 316 test images. On busy scenes (over about 300 people) it **under-counts** (see the scatter in the notebook), which is the usual failure of this kind of model.
- **Important difference from the usual method:** the public Hugging Face copy of ShanghaiTech (`KTAEHWA/shanghaitech-crowd-counting`) has the images and the *total head count per image*, but **not the head coordinates**. So I could not train on point-based density maps. Instead, the network is trained so that **the sum of its density map matches the true count** (weak supervision). The count works well, but the **heat maps are coarse and blurry**: the network learned how many people there are better than exactly where each one stands. The classical heat map is sharper but much less accurate as a count.
- Images were resized to 512 px wide before training and testing. Training took 12 epochs on a CPU, with the MobileNetV2 part frozen.

## How it works
1. Turn head points into a smooth density map. 2. Baseline: edge density correlates with crowd size. 3. Network: frozen MobileNetV2 features to a density map; sum = count. With head coordinates it trains on density maps; with count-only data (as in my run) it trains on the sum.
4. Level thresholds come from the training counts. 5. `app.py`: upload an image, get count + heat map + banner.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `10-crowd-density/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then `python 10-crowd-density/app.py` after training.

## What I learned

I learned that you do not always need dot-by-dot labels: I trained a network so its density map adds up to the real head count, and it reached an error of about 19.6 people per image. It also classified the crowd level 83.2% of the time, against 62.7% for my classical method. It under-counts very big crowds, and because only totals were used, its heat maps are blurry.

## Built with

Python, TensorFlow/Keras, OpenCV, SciPy, Gradio.

## Where it breaks
- Very dense crowds and small, distant heads are under-counted.
- Thresholds are relative to the dataset, not official safety limits - this is not a safety tool.
