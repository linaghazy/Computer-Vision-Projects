"""Chest X-ray screening helpers. EDUCATIONAL PROJECT - not a medical device, not medical advice."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.dl import list_image_folder

DISCLAIMER = ("EDUCATIONAL PROJECT - NOT MEDICAL ADVICE. This model was trained on one public dataset for a university "
              "course. It is not a medical device, has not been clinically validated, and must never be used to diagnose "
              "or rule out disease. If you are worried about your health, see a doctor.")


def find_chestxray_root(path):
    """Folder that contains train/ and test/ (each with NORMAL/ and PNEUMONIA/)."""
    for d in [Path(path), *[p for p in Path(path).rglob("*") if p.is_dir()]]:
        if (d / "train").is_dir() and (d / "test").is_dir() and (d / "train" / "NORMAL").is_dir():
            return d
    raise FileNotFoundError(f"train/ + test/ folders not found under {path}")


def build_splits(root, val_frac=0.15, seed=42):
    """The Kaggle dataset ships a tiny validation set (16 images), so: train+val are merged and re-split 85/15
    (stratified), and the official test folder is kept untouched as the final test set."""
    from sklearn.model_selection import train_test_split
    root = Path(root)
    tr_p, tr_y, classes = list_image_folder(root / "train")
    paths, labels = list(tr_p), list(tr_y)
    if (root / "val").is_dir():
        va_p, va_y, c2 = list_image_folder(root / "val")
        assert c2 == classes
        paths += va_p
        labels += list(va_y)
    p_tr, p_va, y_tr, y_va = train_test_split(paths, np.array(labels), test_size=val_frac, stratify=labels, random_state=seed)
    te_p, te_y, c3 = list_image_folder(root / "test")
    assert c3 == classes
    return {"train": (p_tr, y_tr), "val": (p_va, y_va), "test": (te_p, te_y)}, classes


def sweep_thresholds(y_true, p_pos, thresholds=None):
    """Precision / recall (sensitivity) / specificity / F1 of the positive class at several decision thresholds."""
    y_true, p_pos = np.asarray(y_true), np.asarray(p_pos)
    rows = []
    for t in (thresholds if thresholds is not None else np.round(np.arange(0.1, 0.95, 0.1), 2)):
        pred = p_pos >= t
        tp, fp = int(((pred == 1) & (y_true == 1)).sum()), int(((pred == 1) & (y_true == 0)).sum())
        fn, tn = int(((pred == 0) & (y_true == 1)).sum()), int(((pred == 0) & (y_true == 0)).sum())
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append({"threshold": float(t), "precision": prec, "recall": rec, "specificity": tn / max(tn + fp, 1),
                     "f1": 2 * prec * rec / max(prec + rec, 1e-9), "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return rows


def plot_roc_pr(y_true, p_pos, path=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, precision_recall_curve, roc_curve
    fpr, tpr, _ = roc_curve(y_true, p_pos)
    pr, rc, _ = precision_recall_curve(y_true, p_pos)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set_title(f"ROC (AUC = {auc(fpr, tpr):.3f})"); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
    ax[1].plot(rc, pr); ax[1].set_title("Precision-recall"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision")
    fig.tight_layout()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120)
    return fig


def export_xray_hf(dest, per_class_train=1000, repo="hf-vision/chest-xray-pneumonia", seed=0):
    """Public Hugging Face copy of the Kaggle chest-xray-pneumonia dataset (no account/key needed).
    Writes dest/train/{NORMAL,PNEUMONIA}/ (a class-balanced subset of the official train split, so it trains on a
    CPU runtime) and dest/test/{NORMAL,PNEUMONIA}/ (the FULL official test split, 624 images). Returns dest."""
    import io
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    from PIL import Image
    dest = Path(dest)
    names = ["NORMAL", "PNEUMONIA"]
    files = list_repo_files(repo, repo_type="dataset")
    rng = np.random.default_rng(seed)

    def dump(split, limit):
        shards = sorted(f for f in files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
        counts = {n: 0 for n in names}
        for sh in shards:
            pf = pq.ParquetFile(hf_hub_download(repo, sh, repo_type="dataset"))
            for g in range(pf.num_row_groups):
                for r in pf.read_row_group(g).to_pylist():
                    n = names[int(r["label"])]
                    if limit is not None and counts[n] >= limit:
                        continue
                    d = dest / split / n
                    d.mkdir(parents=True, exist_ok=True)
                    Image.open(io.BytesIO(r["image"]["bytes"])).convert("L").resize((256, 256)).save(d / f"{split}_{n}_{counts[n]:05d}.png")
                    counts[n] += 1
            if limit is not None and all(c >= limit for c in counts.values()):
                break
        return counts

    print("train:", dump("train", per_class_train))
    print("test :", dump("test", None))
    return dest
