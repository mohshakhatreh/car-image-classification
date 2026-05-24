"""
train.py — Four-phase progressive-unfreezing training script
Usage:
    python src/train.py --data_dir /content/stanford_cars --checkpoint_dir /content/checkpoints
"""

import os
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import transforms

from model import CarClassifier
from dataset import build_datasets

# ── Reproducibility ────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(img_size=224):
    train_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, val_tf


def run_epoch(loader, model, optimizer, device, scaler, phase="train"):
    is_train = phase == "train"
    model.train() if is_train else model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss, correct1, correct5, total = 0.0, 0, 0, 0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item() * images.size(0)
            _, pred = outputs.topk(5, dim=1, largest=True, sorted=True)
            correct1 += (pred[:, 0] == labels).sum().item()
            correct5 += sum(labels[i] in pred[i] for i in range(labels.size(0)))
            total += labels.size(0)

    return total_loss / total, correct1 / total, correct5 / total


def train_phase(model, train_loader, val_loader, optimizer, scheduler,
                num_epochs, device, scaler, checkpoint_dir,
                phase_name="P", best_val_acc=0.0, patience=7, min_delta=1e-3):
    history = {"train_loss": [], "val_loss": [], "train_acc1": [], "val_acc1": [], "val_acc5": []}
    es_counter = 0

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc1, _ = run_epoch(train_loader, model, optimizer, device, scaler, "train")
        vl_loss, vl_acc1, vl_acc5 = run_epoch(val_loader, model, None, device, scaler, "val")
        lr = optimizer.param_groups[0]["lr"]

        for k, v in zip(["train_loss","val_loss","train_acc1","val_acc1","val_acc5"],
                        [tr_loss, vl_loss, tr_acc1, vl_acc1, vl_acc5]):
            history[k].append(v)

        print(f"[{phase_name}] Epoch {epoch:03d}/{num_epochs} | "
              f"TrLoss {tr_loss:.4f} TrAcc@1 {tr_acc1:.4f} | "
              f"VlLoss {vl_loss:.4f} VlAcc@1 {vl_acc1:.4f} VlAcc@5 {vl_acc5:.4f} | "
              f"LR {lr:.2e} [{time.time()-t0:.0f}s]")

        if scheduler:
            scheduler.step(vl_loss)

        if vl_acc1 > best_val_acc + min_delta:
            best_val_acc = vl_acc1
            es_counter = 0
            ckpt = {"epoch": epoch, "val_acc": best_val_acc,
                    "model_state": model.state_dict()}
            torch.save(ckpt, os.path.join(checkpoint_dir, "resnet50_best.pth"))
            print(f"  ✓ Checkpoint saved (val_acc={best_val_acc:.4f})")
        else:
            es_counter += 1
            if es_counter >= patience:
                print(f"  Early stopping triggered after {epoch} epochs.")
                break

    return best_val_acc, history


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    cfg = {
        "train_dir":   os.path.join(args.data_dir, "cars_train/cars_train"),
        "annot_train": os.path.join(args.data_dir, "car_devkit/devkit/cars_train_annos.mat"),
        "meta_path":   os.path.join(args.data_dir, "car_devkit/devkit/cars_meta.mat"),
    }

    train_tf, val_tf = get_transforms()
    train_ds, val_ds, test_ds, class_names = build_datasets(cfg, train_tf, val_tf)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    model = CarClassifier(num_classes=196, dropout=0.5).to(device)
    scaler = GradScaler()
    best_acc = 0.0

    # ── Phase 1: Head only ────────────────────────────────────────────────
    model.freeze_backbone()
    opt1 = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=1e-2, weight_decay=1e-4)
    best_acc, _ = train_phase(model, train_loader, val_loader, opt1, None,
                              10, device, scaler, args.checkpoint_dir,
                              "P1", best_acc)

    # ── Phase 2: Head + Layer3 + Layer4 ──────────────────────────────────
    model.unfreeze_top_layers()
    opt2 = optim.Adam([
        {"params": list(model._head_params()),          "lr": 1e-4},
        {"params": list(model._top_backbone_params()),  "lr": 1e-5},
    ], weight_decay=1e-4)
    sched2 = optim.lr_scheduler.ReduceLROnPlateau(opt2, mode="min", factor=0.5, patience=3)
    best_acc, _ = train_phase(model, train_loader, val_loader, opt2, sched2,
                              25, device, scaler, args.checkpoint_dir,
                              "P2", best_acc)

    # ── Phase 3: + Layer2 ────────────────────────────────────────────────
    for param in model.backbone.layer2.parameters():
        param.requires_grad = True
    opt3 = optim.Adam([
        {"params": list(model._head_params()),                     "lr": 5e-5},
        {"params": list(model._top_backbone_params()),             "lr": 5e-6},
        {"params": list(model.backbone.layer2.parameters()),       "lr": 1e-6},
    ], weight_decay=1e-4)
    sched3 = optim.lr_scheduler.ReduceLROnPlateau(opt3, mode="min", factor=0.3, patience=2)
    best_acc, _ = train_phase(model, train_loader, val_loader, opt3, sched3,
                              20, device, scaler, args.checkpoint_dir,
                              "P3", best_acc)

    # ── Phase 4: Fine polish ──────────────────────────────────────────────
    opt4 = optim.Adam([
        {"params": list(model._head_params()),                     "lr": 1e-5},
        {"params": list(model._top_backbone_params()),             "lr": 1e-6},
        {"params": list(model.backbone.layer2.parameters()),       "lr": 5e-7},
    ], weight_decay=1e-4)
    sched4 = optim.lr_scheduler.ReduceLROnPlateau(opt4, mode="min", factor=0.3, patience=3)
    train_phase(model, train_loader, val_loader, opt4, sched4,
                20, device, scaler, args.checkpoint_dir,
                "P4", best_acc)

    print(f"\nTraining complete. Best val acc: {best_acc:.4f}")
    print(f"Best checkpoint saved to: {args.checkpoint_dir}/resnet50_best.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",       default="/content/stanford_cars")
    parser.add_argument("--checkpoint_dir", default="/content/checkpoints")
    main(parser.parse_args())
