# Chest X-Ray Screening Classifier

> **EDUCATIONAL PROJECT - NOT MEDICAL ADVICE.** Trained on one public dataset for a university course. It is not a medical device, has not been clinically validated, and must never be used to diagnose or rule out disease. If you are worried about your health, see a doctor.

Transfer learning (MobileNetV2) to tell NORMAL from PNEUMONIA chest X-rays, evaluated with **precision, recall and a confusion matrix** - not just accuracy.

**Creative part - threshold slider:** move the decision threshold in the app and watch precision and recall trade off (for screening you usually want high recall).

## Result

Official test set (624 X-rays: 234 normal, 390 pneumonia), model trained on 1,000 + 1,000 images, CPU run:

| Threshold 0.5 | Value |
|---|---|
| Accuracy | **75.6%** |
| PNEUMONIA recall (cases caught) | **99.2%** (387 of 390) |
| PNEUMONIA precision | **72.2%** |
| NORMAL recall (healthy correctly cleared) | **36.3%** (85 of 234) |
| ROC-AUC | **0.947** |

![confusion matrix](results/confusion_matrix.png)

**How to read this honestly.** At 0.5 the model almost never misses pneumonia, but it also calls 149 of the 234 normal X-rays "pneumonia". The ROC-AUC of 0.947 says the model *ranks* cases well, so the weak point is the default threshold, not only the model. Raising the threshold helps:

| Threshold | Precision | Recall | Normals cleared | Missed cases |
|---|---|---|---|---|
| 0.50 | 0.722 | 0.992 | 85 / 234 | 3 |
| 0.70 | 0.746 | 0.987 | 103 / 234 | 5 |
| 0.90 | 0.801 | 0.969 | 140 / 234 | 12 |

That trade-off is exactly what the threshold slider in the app shows (curves: `results/roc_pr.png`). The test set comes from a different distribution than the training set, which is a known reason this dataset's test accuracy is lower than its validation accuracy. Fine-tuning was also unstable (the loss jumped at the start of fine-tuning), so a lower fine-tuning learning rate is the first thing I would try.

![roc and precision-recall](results/roc_pr.png)

**Grad-CAM check (`results/gradcam_cases.png`).** In several examples the hot spots sit on the image edges and the letter marker ("R"), not on the lungs. That suggests the model partly uses image quirks as shortcuts, so these numbers should not be read as "it understands disease".

![gradcam](results/gradcam_cases.png)

*(Data: the public Hugging Face copy `hf-vision/chest-xray-pneumonia` of the Kaggle "Chest X-Ray Images (Pneumonia)" dataset, so no Kaggle key was needed. I used a class-balanced subset of 1,000 images per class for training so it runs on a CPU, and the full official test set. The notebook re-splits train/val 85/15 and keeps the test set untouched.)*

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

Accuracy alone can hide problems. At the default threshold the model caught 99.2% of pneumonia cases, but it only cleared 36.3% of normal X-rays, so many healthy people would be flagged. I also saw in Grad-CAM that it sometimes looks at image edges and the letter marker, so the model can learn shortcuts, and this is a study project, not a medical tool.

## Built with

Python, TensorFlow/Keras, scikit-learn, Gradio.

## Where it breaks
- One hospital's images: a different scanner or hospital will probably score lower.
- The model may learn image quirks instead of lung features; Grad-CAM-style checks would be the next step.
- Errors here mean missed or false alarms in a real setting, which is why it is labelled educational only.
