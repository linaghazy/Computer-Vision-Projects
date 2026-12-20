# Arabic Handwritten Character Classifier

A small CNN that recognises a single handwritten Arabic letter (28 classes) and shows the predicted letter with its confidence.
This is **character classification, not OCR** (it does not read words or lines).

**Creative part - draw-a-letter app:** draw a letter with the mouse in the Gradio sketchpad and the model guesses it live.
The drawing is centred and resized the same way as the training images, and the notebook checks that this drawing path gives the same answer as the direct one.

## Result

Test accuracy on AHCD: **fill from your Colab run** (macro-F1: **fill**). Most confused letter pairs are listed in the notebook.

## How it works
1. Load the AHCD CSV files (32x32 images), normalise, stratified split. 2. Small CNN (conv + BatchNorm + dropout), augmentation with small shifts/rotations.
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
