"""Getting leaf images into the `root/<class>/*.jpg` layout the notebook expects."""
from __future__ import annotations

from pathlib import Path

import cv2

from common.dl import IMG_EXT


def find_class_root(path, min_classes=3):
    """Dig through a downloaded/unzipped dataset to the folder whose sub-folders are the classes
    (the one with the most image-containing sub-folders)."""
    best, best_n = None, 0
    for d in [Path(path), *[p for p in Path(path).rglob("*") if p.is_dir()]]:
        subs = [s for s in d.iterdir() if s.is_dir() and any(f.suffix.lower() in IMG_EXT for f in s.iterdir())]
        if len(subs) > best_n:
            best, best_n = d, len(subs)
    if best is None or best_n < min_classes:
        raise FileNotFoundError(f"Could not find class folders under {path}")
    return best


def filter_classes(root, dest, name_contains="Tomato", max_per_class=None):
    """Copy only classes whose folder name contains `name_contains` (e.g. just the tomato diseases) into `dest`."""
    import shutil
    dest = Path(dest)
    for cls in sorted(Path(root).iterdir()):
        if cls.is_dir() and name_contains.lower() in cls.name.lower():
            files = [f for f in sorted(cls.iterdir()) if f.suffix.lower() in IMG_EXT][:max_per_class]
            (dest / cls.name).mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy(f, dest / cls.name / f.name)
    return str(dest)


def export_plantvillage_tfds(dest, name_contains="tomato", per_class=200):
    """Download PlantVillage through TensorFlow Datasets (works in Colab, ~1 GB, takes a few minutes) and write
    `per_class` images of every class whose name contains `name_contains` into dest/<class>/."""
    import tensorflow_datasets as tfds
    ds, info = tfds.load("plant_village", split="train", with_info=True, as_supervised=True)
    names = info.features["label"].names
    wanted = {i: n for i, n in enumerate(names) if name_contains.lower() in n.lower()}
    counts = {i: 0 for i in wanted}
    dest = Path(dest)
    for i, n in wanted.items():
        (dest / n).mkdir(parents=True, exist_ok=True)
    for img, lab in ds.as_numpy_iterator():
        lab = int(lab)
        if lab in wanted and counts[lab] < per_class:
            cv2.imwrite(str(dest / wanted[lab] / f"{counts[lab]:04d}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            counts[lab] += 1
        if all(c >= per_class for c in counts.values()):
            break
    return str(dest), {wanted[i]: c for i, c in counts.items()}


def export_plantvillage_hf(dest, name_contains="tomato", per_class=200, repo="DScomp380/plant_village", seed=0):
    """Backup source: the PlantVillage copy on the Hugging Face Hub (no account needed, works in Colab).
    Streams the dataset and writes `per_class` images per matching class into dest/<class>/."""
    import io
    from datasets import Image as HFImage, load_dataset
    from PIL import Image
    ds = load_dataset(repo, split="train", streaming=True).cast_column("image", HFImage(decode=False))
    names = ds.features["label"].names
    wanted = {i: n for i, n in enumerate(names) if name_contains.lower() in n.lower()}
    counts = {i: 0 for i in wanted}
    dest = Path(dest)
    for n in wanted.values():
        (dest / n).mkdir(parents=True, exist_ok=True)
    for row in ds.shuffle(seed=seed, buffer_size=2000):
        lab = row["label"]
        if lab in wanted and counts[lab] < per_class:
            img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            img.save(dest / wanted[lab] / f"{counts[lab]:04d}.jpg", quality=92)
            counts[lab] += 1
        if all(c >= per_class for c in counts.values()):
            break
    return str(dest), {wanted[i]: c for i, c in counts.items()}
