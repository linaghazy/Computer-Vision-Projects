# Arabic Handwritten Character Classifier

A small CNN that recognises a single handwritten Arabic letter (29 classes in the Hijja data I trained on) and shows the predicted letter with its confidence.
This is **character classification, not OCR** (it does not read words or lines).

**Creative part - draw-a-letter app:** draw a letter with the mouse in the Gradio sketchpad and the model guesses it live.
The drawing is centred and resized the same way as the training images, and the notebook checks that this drawing path gives the same answer as the direct one.

## Result

Real run in Google Colab (CPU) on **Hijja** (handwritten Arabic letters written by children), 29 classes, 400 images per letter
(9,280 for training and 2,320 held-out test images, 32x32 grayscale).

**Test accuracy: 58.4%** on the 2,320 unseen images (chance would be about 3.4%).

**Honest reading:** this is a hard dataset (children's handwriting is messy, many letters differ only by a dot, and 32x32 pixels hide the dots), and I trained a small CNN for a short time on a subset (400 per letter, not the full ~47,000 images). The confusion matrix has a clear diagonal, but many mistakes are visually similar letters, and `results/mistakes.png` in the notebook shows examples. The notebook also checks that the drawing pipeline (crop, centre, resize) gives the same answer as direct prediction; it passed on the test samples I looked at, but I did not record the exact count.
Using the full dataset, more epochs and a GPU would be the next step; I did not test that.

*Data: Hijja via the Hugging Face copy `arbml/Hijja2` (`DATA_SOURCE = "huggingface"`). Hijja replaces AHCD here because Kaggle needs an account key.*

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

*(Write 2-3 sentences in your own words.)*

## Built with

Python, TensorFlow/Keras, NumPy, scikit-learn, Gradio.

## Where it breaks
- Trained on one writing style; your own drawings with thick strokes or odd shapes may be wrong.
- Several Arabic letters differ only by dots, which are tiny at 32x32.
