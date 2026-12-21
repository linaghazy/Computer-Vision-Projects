# Crop Leaf-Disease Classifier

Classifies a leaf photo as healthy or one of several diseases. I first build a **classical baseline** (colour histograms,
colour moments, texture + kNN) and then a **transfer-learning CNN** (frozen MobileNetV2, then fine-tuned), and compare them honestly.

**Creative part - Grad-CAM:** the app highlights *where on the leaf* the CNN looked, plus the top-3 guesses with confidence.

## Result

Real run in Google Colab (CPU), PlantVillage **tomato** leaves, 10 classes (9 diseases + healthy), 100 images per class
(700 train / 150 validation / 150 test, split per class so the test images are never seen in training).

| Model | Test accuracy |
|---|---|
| Classical (HSV colour + texture + kNN) | **84.0%** |
| MobileNetV2 transfer learning (frozen head, then fine-tuned) | **78.7%** |

**Honest reading:** the simple classical model beat the CNN here. Likely reasons: only 100 images per class and CPU-length training, so the CNN had little data to adapt to, and PlantVillage photos are taken on a plain background, so colour alone already separates many diseases. The fine-tuning step also made training accuracy dip before recovering (see `training_curves` in the notebook). With more images per class and a GPU I would expect the CNN to win; I did not test that.
The confusion matrix shows the weakest classes: Early blight and Target spot are each recognised only about 53% of the time, and Target spot is often mistaken for two-spotted spider mites (about a third of its test images).

![confusion matrix](results/confusion_matrix.png)

![Grad-CAM examples](results/gradcam_examples.png)
*Grad-CAM on test leaves (green title = correct, red = wrong). The heat sits on the leaf in most cases, but a few wrong guesses show the model was unsure.*

*Data: PlantVillage via the Hugging Face copy `DScomp380/plant_village` (the original download site refused the download, `DATA_SOURCE = "huggingface"` in the notebook).*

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

I expected the deep-learning model to win, but my simple colour and texture method got 84.0% and the CNN got 78.7%. With only 100 images per class and a CPU, the CNN did not have enough to learn from. The confusion matrix and Grad-CAM helped me see which diseases get mixed up, and I learned not to trust a model just because it sounds more advanced.

## Built with

Python, OpenCV, scikit-learn, TensorFlow/Keras, Gradio.

## Where it breaks
- Clean lab-style backgrounds: real field photos (soil, shadows, several leaves) will be worse.
- Similar-looking diseases (early vs late blight) get confused - see the confusion matrix.
