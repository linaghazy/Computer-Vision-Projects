# Arabic Handwritten Character Classifier

A small CNN that recognises a single handwritten Arabic letter (29 classes in the Hijja data I trained on) and shows the predicted letter with its confidence.
This is **character classification, not OCR** (it does not read words or lines).

**Creative part - draw-a-letter app:** draw a letter with the mouse in the Gradio sketchpad and the model guesses it live.
The drawing is cropped, centred and resized to 32x32 before prediction. **Known limitation:** this does not match the training images well enough yet (see the check in the Result section), so the draw-a-letter app is less reliable than the test accuracy suggests.

## Result

Real run in Google Colab (CPU) on **Hijja** (handwritten Arabic letters written by children), 29 classes, 400 images per letter
(9,280 for training and 2,320 held-out test images, 32x32 grayscale).

**Test accuracy: 58.4%** on the 2,320 unseen images (chance would be about 3.4%).

**Honest reading:** this is a hard dataset (children's handwriting is messy, many letters differ only by a dot, and 32x32 pixels hide the dots), and I trained a small CNN for a short time on a subset (400 per letter, not the full ~47,000 images). The confusion matrix has a clear diagonal, but many mistakes are visually similar letters, and `results/mistakes.png` in the notebook shows examples. The notebook also checks the drawing pipeline (crop, centre, resize) against direct prediction: **it gives the same answer for only 74 of 200 test samples (37%)**, so it does not match well. A likely cause is that the pipeline stretches every letter to fill the frame, while the training images keep each letter's natural size and position; I did not fix or test this.
Using the full dataset, more epochs and a GPU would be the next step; I did not test that.

*Data: Hijja via the Hugging Face copy `arbml/Hijja2` (`DATA_SOURCE = "huggingface"`). Hijja replaces AHCD here because Kaggle needs an account key.*

![confusion matrix](results/confusion_matrix.png)
*29 letters, 2,320 test images, macro-F1 0.566. Most confused: ya as ba (29 images), kaf as lam (28).*

![mistakes](results/mistakes.png)
*First 10 mistakes (true letter, predicted letter and confidence on top of each image).*

## How it works
1. Load the Hijja images (or the AHCD CSV files), resized to 32x32, normalise, stratified split. 2. Small CNN (conv + BatchNorm + dropout), augmentation with small shifts/rotations.
3. Evaluate with a confusion matrix and the most-confused pairs. 4. `app.py` preprocesses a drawing and predicts.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `08-arabic-character-classifier/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. T4 GPU is faster but CPU also works.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then `python 08-arabic-character-classifier/app.py` after training.

## What I learned

This was the hardest dataset for me: 29 letters, many of them differ only by a dot, and 32x32 pixels hide the dots, so I got 58.4%. The biggest lesson was to test the whole app path and not only the test set. My drawing pipeline matched the direct prediction on only 74 of 200 samples, so the app is weaker than the accuracy suggests.

## Built with

Python, TensorFlow/Keras, NumPy, scikit-learn, Gradio.

## Where it breaks
- Trained on one writing style; your own drawings with thick strokes or odd shapes may be wrong.
- Several Arabic letters differ only by dots, which are tiny at 32x32.
