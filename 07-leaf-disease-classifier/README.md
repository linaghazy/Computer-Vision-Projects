# Crop Leaf-Disease Classifier

Classifies a leaf photo as healthy or one of several diseases. I first build a **classical baseline** (colour histograms,
colour moments, texture + kNN) and then a **transfer-learning CNN** (frozen MobileNetV2, then fine-tuned), and compare them honestly.

**Creative part - Grad-CAM:** the app highlights *where on the leaf* the CNN looked, plus the top-3 guesses with confidence.

## Result

| Model | Test accuracy |
|---|---|
| Classical (HSV + LBP + kNN) | **fill from your Colab run** |
| MobileNetV2 transfer learning | **fill from your Colab run** |

*(Dataset: PlantVillage, via `tensorflow_datasets` or Kaggle. Note PlantVillage photos have plain backgrounds, so field photos will score lower - mention that in your write-up.)*

## How it works
1. Split the data per class (stratified) so test images are never seen in training.
2. Baseline: hand-made features + kNN. 3. CNN: MobileNetV2 ImageNet features + small softmax head, class weights, augmentation, then fine-tune the top layers.
4. Evaluate: accuracy, per-class F1, confusion matrix. 5. `app.py`: upload a leaf, get prediction + Grad-CAM.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `07-leaf-disease-classifier/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then `python 07-leaf-disease-classifier/app.py` after the notebook has saved the model.

## What I learned

*(Write 2-3 sentences in your own words.)*

## Built with

Python, OpenCV, scikit-learn, TensorFlow/Keras, Gradio.

## Where it breaks
- Clean lab-style backgrounds: real field photos (soil, shadows, several leaves) will be worse.
- Similar-looking diseases (early vs late blight) get confused - see the confusion matrix.
