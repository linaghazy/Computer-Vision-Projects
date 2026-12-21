# Panorama Stitcher

Joins three overlapping photos (left, middle, right) into one wide picture. I first build the stitching step by step to understand it, then compare with OpenCV's ready-made stitcher.

**Creative part:** an *alignment check* that lays the warped left photo over the middle one at 50% so I can see by eye whether the match is correct, and a view of only the RANSAC inlier matches.

## Result

![Final panorama](../final_panorama.jpg)

The notebook finished and saved `final_panorama.jpg`. **Honest reading:** the result is small and strongly curved at the sides, so it is not a clean panorama yet. The photos were not taken from one fixed point, and I did not measure a quality number (no inlier count was saved from my run), so I do not claim one here.

## How it works
1. Detect ORB keypoints (up to 5000) in each photo. 2. Match them with Hamming distance and keep only good matches (ratio test, 0.75).
3. Estimate a homography with RANSAC (5 px threshold). 4. Warp one photo into the other's view and merge. 5. Repeat for the third photo, then run `cv2.Stitcher_create` for the final panorama.

## How to run (Google Colab)
1. Open `2_panorama_stitcher.ipynb` (in the repo root) in Colab: *File > Open notebook > GitHub*.
2. Upload your three photos as `left.jpeg`, `middle.jpeg`, `right.jpeg` to the Files panel (the photos are not in the repo).
3. Run all cells from top to bottom. The result is saved as `final_panorama.jpg`.

## What I learned
Finding matching points is easy; choosing only the *good* ones is the real work. The ratio test and RANSAC removed wrong matches, and the alignment check let me see problems with my own eyes. I also learned that photos should be taken from one spot, only turning the camera, or the result bends.

## Built with
Python, OpenCV, NumPy, Matplotlib, Google Colab. MIT License (see repo root).
