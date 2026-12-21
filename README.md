# Automatic Document Scanner

A computer-vision project that converts an angled phone photo of a document into a flat, black-and-white scanned image.

## Example Result

![Final scanned document](scanned_document.png)

## Pipeline

1. Convert the image to grayscale.
2. Apply Gaussian blur to reduce noise.
3. Detect page edges using Canny edge detection.
4. Detect a four-corner document contour.
5. Apply a perspective transformation using homography.
6. Use `warpPerspective` to flatten the document.
7. Apply adaptive thresholding to create a scanned effect.

## Dataset

I tested the scanner using 30 self-captured document images with different angles, lighting conditions, shadows, and backgrounds.

## Creativity Feature

The project can batch-process multiple document images and combine successful scans into one PDF file.

## How to Run

1. Open `document_scanner.ipynb` in Google Colab.
2. Upload a document image to Colab.
3. Set the correct image path in `image_name`.
4. Run all cells from top to bottom.
5. Download the resulting scanned image.

## Built With

Python · OpenCV · NumPy · Matplotlib · Google Colab

## Course

Computer Vision — MSA University

## What I learned

Building this showed me that a scanner is really a chain of simple steps: if the page edges are found wrongly, everything after that (flattening, thresholding) goes wrong too. Photos with shadows or a background that looks like the paper were the hardest, so testing on 30 different photos taught me more than one clean example.

## Other projects in this repo

### 2. Panorama stitcher (`2_panorama_stitcher.ipynb`)
Joins three overlapping photos into one panorama: ORB features, ratio-test matching, RANSAC homography, then warping and blending. 
**What I learned:** matching points is easy, but picking only the good ones is what makes it work. The ratio test and RANSAC threw away the wrong matches, and the alignment check (one image laid over the other) showed me right away when the homography was off.

### 3. Egyptian coin counter (`3_egyptian_coin_counter.ipynb`)
Finds round coins with the Hough circle transform and sorts them into 25 piastres, 50 piastres and 1 pound by radius, then adds up the total. 
**What I learned:** the coin size in pixels depends on the photo, so my radius limits only work for this kind of setup. I also had to cut the ruler out of the picture, because it confused the detector, and I learned how much the Hough settings (like minimum distance and radius range) change the result.

### 4. Bubble-sheet exam grader (`4-bubble-sheet-grader/`, `4_grader_demo.ipynb`)
Grades a multiple-choice sheet from a photo and flags sheets it is not sure about. In my demo it read 298 of 300 bubbles correctly (99.3%). 
**What I learned:** it is better to flag a blank or double-marked answer for a person to check than to guess a grade. Measuring how filled each bubble is (a fill ratio) was a much steadier method than just looking at the colour.

