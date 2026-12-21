# Cairo Junction Vehicle Counter

Watches a traffic video, tracks each vehicle and **counts it once when it crosses a line**, split into car / bus / truck / motorcycle,
with live totals drawn on the video.

**Creative part - traffic trail heat map + flow chart:** all vehicle paths are drawn on one heat map of the road, and a chart shows how many vehicles passed every 5 seconds.

## Result

**Tested on a generated clip with known ground truth (520 frames, 25 fps), not on real footage.** The counter found **19 of the 19** vehicles that cross the line, and the per-class counts matched too (9 cars, 4 motorcycles, 3 buses, 3 trucks).
This shows the pipeline (background subtraction, tracking, line crossing, size rules) works when the scene is clean. **It does not show how accurate it is on a real road.** I have not run it on a real traffic video yet, so I report no real-world error here.
To get a real number: run the notebook on your own short clip (`DATA_SOURCE = "upload"`), count the vehicles by hand, and compare.

![synthetic demo](results/demo_synthetic.png)
*Output on the generated test clip (not real footage): counting line with live totals, trail heat map, and vehicles per 5 seconds.*

## How it works
1. Background subtraction (MOG2) finds moving blobs. 2. A centroid tracker gives each blob an ID. 3. A vehicle is counted when its path crosses the counting line (once per ID).
4. Class = size rules, or a small CNN trained on crops of your own tracked vehicles (label them in the notebook). 5. Save an annotated video, trail heat map and per-interval chart.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `09-vehicle-counter/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. CPU is enough. Upload your own traffic clip (keep it short, under ~1 minute) to the Colab files panel, or use a clip from a public dataset - **do not commit big videos**.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then open the notebook in Jupyter.

## What I learned

I learned how a counter is built from small parts: background subtraction, tracking each vehicle, and counting it once when it crosses a line. I tested it on a clip I generated with known truth and it counted 19 of 19, but that is an easy scene. I still need a real traffic video before I can say how well it works on a real road.

## Built with

Python, OpenCV, NumPy, TensorFlow/Keras (optional crop classifier).

## Where it breaks
- Background subtraction merges vehicles that overlap, so queues are under-counted.
- Shadows, camera shake and slow or stopped traffic hurt it. Fixed camera only.
- Size rules mix up a large car and a small truck.
