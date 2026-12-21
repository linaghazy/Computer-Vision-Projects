# Egyptian Coin Counter

Finds the coins in a photo, tells which coin each one is (25 piastres, 50 piastres or 1 pound) from its size, and adds up the total money.

**Creative part:** every coin gets a label drawn on it and the notebook prints a count per coin type plus the total value.

## Result

![Coins detected and labelled](../coin_counter_result.jpg)

On my test image the counter found **10 of 10 coins** and, checking by eye, labelled all of them correctly: 3 x 1 pound, 3 x 25 piastres, 4 x 50 piastres (total 575 piastres). This is **one image**, so it shows the idea works but it is not a measured accuracy.

## How it works
1. Cut off the bottom of the picture (the ruler confuses the detector). 2. Grayscale + Gaussian blur.
3. Hough circle transform finds the round coins. 4. The circle radius decides the type (about <= 108 px = 25 pt, <= 118 px = 50 pt, bigger = 1 pound). 5. Draw labels and sum the values.

## How to run (Google Colab)
1. Open `3_egyptian_coin_counter.ipynb` (in the repo root) in Colab: *File > Open notebook > GitHub*.
2. Upload your coin photo as `coins.png` to the Files panel (not in the repo).
3. Run all cells. The result is saved as `coin_counter_result.jpg`.

**Limit:** the radius limits are tuned for this photo (same camera distance). A photo taken closer or farther needs new limits.

## What I learned
Coin size in pixels depends on how far the camera is, so my radius rules only work for one setup. I learned how much the Hough settings (minimum distance, radius range) change the result, and that removing the ruler from the picture mattered as much as the detector itself.

## Built with
Python, OpenCV, NumPy, Matplotlib, Google Colab. MIT License (see repo root).
