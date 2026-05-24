"""
dataset.py — Stanford Cars custom Dataset
Loads images via .mat annotation files and crops to bounding boxes.
"""

import os
import scipy.io
import numpy as np
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


class StanfordCarsDataset(Dataset):
    """
    Stanford Cars dataset loaded from .mat annotation files.
    Crops each image to its bounding box annotation.

    Args:
        img_dir   : directory containing flat image files
        annot_mat : path to cars_train_annos.mat or cars_test_annos.mat
        meta_mat  : path to cars_meta.mat  (for class names)
        transform : torchvision transforms to apply
        indices   : optional subset of annotation indices
    """

    def __init__(self, img_dir, annot_mat, meta_mat, transform=None, indices=None):
        self.img_dir = img_dir
        self.transform = transform

        # Load annotations
        annots = scipy.io.loadmat(annot_mat)["annotations"][0]
        meta = scipy.io.loadmat(meta_mat)["class_names"][0]
        self.class_names = [str(meta[i][0]) for i in range(len(meta))]

        records = []
        for ann in annots:
            fname = str(ann["fname"][0])
            x1, y1, x2, y2 = (
                int(ann["bbox_x1"]),
                int(ann["bbox_y1"]),
                int(ann["bbox_x2"]),
                int(ann["bbox_y2"]),
            )
            label = int(ann["class"]) - 1  # 0-indexed
            records.append((fname, x1, y1, x2, y2, label))

        if indices is not None:
            records = [records[i] for i in indices]

        self.records = records
        self.labels = [r[5] for r in records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        fname, x1, y1, x2, y2, label = self.records[idx]
        img_path = os.path.join(self.img_dir, fname)
        img = Image.open(img_path).convert("RGB")
        img = img.crop((x1, y1, x2, y2))
        if self.transform:
            img = self.transform(img)
        return img, label


def build_datasets(cfg, train_transform, val_transform):
    """
    Build train/val/test Dataset objects from the config dict.
    Returns (train_dataset, val_dataset, test_dataset, class_names).
    """
    full = StanfordCarsDataset(
        cfg["train_dir"], cfg["annot_train"], cfg["meta_path"], transform=None
    )
    class_names = full.class_names
    n = len(full)
    indices = list(range(n))
    labels = full.labels

    # 70 / 15 / 15 split (stratified)
    train_idx, temp_idx, _, temp_labels = train_test_split(
        indices, labels, test_size=0.30, random_state=42, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=42, stratify=temp_labels
    )

    train_ds = StanfordCarsDataset(
        cfg["train_dir"], cfg["annot_train"], cfg["meta_path"],
        transform=train_transform, indices=train_idx
    )
    val_ds = StanfordCarsDataset(
        cfg["train_dir"], cfg["annot_train"], cfg["meta_path"],
        transform=val_transform, indices=val_idx
    )
    test_ds = StanfordCarsDataset(
        cfg["train_dir"], cfg["annot_train"], cfg["meta_path"],
        transform=val_transform, indices=test_idx
    )
    return train_ds, val_ds, test_ds, class_names
