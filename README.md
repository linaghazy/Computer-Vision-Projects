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
