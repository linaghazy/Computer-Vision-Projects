# Chest X-Ray Screening Classifier

> **EDUCATIONAL PROJECT - NOT MEDICAL ADVICE.** Trained on one public dataset for a university course. It is not a medical device, has not been clinically validated, and must never be used to diagnose or rule out disease. If you are worried about your health, see a doctor.

Transfer learning (MobileNetV2) to tell NORMAL from PNEUMONIA chest X-rays, evaluated with **precision, recall and a confusion matrix** - not just accuracy.

**Creative part - threshold slider:** move the decision threshold in the app and watch precision and recall trade off (for screening you usually want high recall).

## Result

At threshold 0.5 on the official test set: precision **fill**, recall **fill**, ROC-AUC **fill**. Confusion matrix in `results/`.
*(Dataset: Kaggle "Chest X-Ray Images (Pneumonia)". Its classes are imbalanced and the official validation set is tiny, so the notebook re-splits train+val and keeps the official test set untouched.)*

## How it works
1. Re-split train/val (85/15), keep test. 2. Class weights for the imbalance. 3. Frozen MobileNetV2 + head, then fine-tune.
4. Threshold sweep, ROC and precision-recall curves, confusion matrix. 5. `app.py` shows the disclaimer with every prediction.

## How to run (Google Colab - easiest)

1. Push this repo to GitHub (public). Open `11-medical-xray-screening/demo.ipynb` in Colab: *File > Open notebook > GitHub tab*, or open it from the repo page.
2. Runtime > Change runtime type > **T4 GPU**.
3. Run the first cell - it clones the repo and installs what is needed. Then run the rest top to bottom.
4. Set `DATA_SOURCE` near the top to the real dataset (`"synthetic"` is only a quick smoke test; its numbers are not results).
5. When you are happy with the results, set `PUSH = True` in the last cell. It asks for a GitHub token with a hidden prompt, pushes `results/` once and never stores the token. **Never paste a token or `kaggle.json` into a file in the repo.**

Locally: `pip install -r requirements.txt` then `python 11-medical-xray-screening/app.py` after training.

## What I learned

*(Write 2-3 sentences in your own words.)*

## Built with

Python, TensorFlow/Keras, scikit-learn, Gradio.

## Where it breaks
- One hospital's images: a different scanner or hospital will probably score lower.
- The model may learn image quirks instead of lung features; Grad-CAM-style checks would be the next step.
- Errors here mean missed or false alarms in a real setting, which is why it is labelled educational only.
