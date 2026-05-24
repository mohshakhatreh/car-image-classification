# 🚗 Car Image Classification using Deep Learning
### Stanford Cars Dataset — ResNet50 Transfer Learning

> **Course Project** | Deep Learning  
> **Team:** Abdullah Hammam · Mohammed Shakhatreh · Mohammed Abu Alsheikh

---

## 📋 Results at a Glance

| Metric | Value |
|---|---|
| **Top-1 Accuracy** | **71.44%** |
| **Top-5 Accuracy** | **91.24%** |
| Macro Precision | 0.7344 |
| Macro Recall | 0.7114 |
| Macro F1-Score | 0.7089 |
| Inference Latency (T4 GPU) | ~12 ms/image |

---

## 🗂 Repository Structure

```
car-image-classification/
│
├── notebooks/
│   ├── Milestone2_Model_Implementation.ipynb   # Full training pipeline
│   └── Milestone3_Evaluation_Demo.ipynb        # Evaluation + Gradio demo
│
├── src/
│   ├── model.py       # CarClassifier (ResNet50 + custom head)
│   ├── dataset.py     # StanfordCarsDataset + data splits
│   ├── train.py       # 4-phase progressive training script
│   ├── inference.py   # CLI prediction tool
│   └── app.py         # Gradio web demo
│
├── docs/
│   ├── Final_Technical_Report.docx       # Full technical write-up
│   ├── Project_Presentation.pptx         # Slide deck
│   ├── Milestone1_Problem_Definition.pdf # Problem statement
│   └── Milestone2_Report.pdf             # Model implementation report
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Model Architecture

We use a **ResNet50** backbone pretrained on ImageNet-1K, with the standard classification head replaced by:

```
ResNet50 Backbone (ImageNet pre-trained)
  └─ Global Average Pool  →  2048-d feature vector
  └─ Linear(2048 → 512)
  └─ BatchNorm1d(512)
  └─ ReLU
  └─ Dropout(p=0.5)
  └─ Linear(512 → 196)
```

Total trainable parameters (fully unfrozen): **~24.5 M**

---

## 🏋️ Training Strategy

Training follows a **4-phase progressive unfreezing** schedule with differential learning rates to protect ImageNet features during early training:

| Phase | Trainable Layers | Head LR | Backbone LR | Epochs |
|---|---|---|---|---|
| **P1** | Head only (backbone frozen) | 1e-2 | — | 10 |
| **P2** | Head + Layer3 + Layer4 | 1e-4 | 1e-5 | 25 |
| **P3** | Head + Layer2 + Layer3 + Layer4 | 5e-5 | 1e-6 | 20 |
| **P4** | Same as P3 (lower LR polish) | 1e-5 | 5e-7 | 12 (early stopped) |

**Key techniques:**
- Mixed precision training (`torch.cuda.amp`) for ~2× GPU speedup
- ReduceLROnPlateau scheduler on validation loss
- Early stopping with patience=7, min_delta=1e-3
- Best-checkpoint saving every epoch

---

## 📊 Dataset

**Stanford Cars Dataset** — 16,185 images across **196 fine-grained classes** (make + model + year)

| Split | Images |
|---|---|
| Train | 5,700 |
| Validation | 1,222 |
| Test | 1,222 |
| **Total (labeled)** | **8,144** |

**Preprocessing pipeline:**
1. Crop to bounding box (from `.mat` annotations) — removes background
2. Resize to 256px short edge → CenterCrop 224×224
3. Normalize with ImageNet statistics
4. Train augmentation: RandomCrop, HFlip, ColorJitter, RandomRotation(±15°)

Class distribution: 24–68 images per class, mean ≈ 41.6

---

## 📈 Key Results

### Confusion Patterns
The model's most common errors are visually justified — nearly identical vehicles:

| True Class | Predicted As | Count |
|---|---|---|
| Audi TTS Coupe 2012 | Audi TT Hatchback 2011 | 4 |
| Chevrolet Express Cargo Van 2007 | GMC Savana Van 2012 | 3 |
| Chevrolet Silverado 1500 Regular Cab 2012 | Silverado 1500 Extended Cab 2012 | 3 |

### Confidence Calibration
- Mean confidence on **correct** predictions: **0.79**
- Mean confidence on **incorrect** predictions: **0.41**

The model is well-calibrated — low confidence is a reliable signal of uncertainty.

### Grad-CAM Interpretability
Gradient-weighted class activation maps confirm the model attends to the right regions: **front grille and headlights** for sedans/coupes, **wheel arches and profile** for SUVs, **rear cargo area** for vans and pickups.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
```bash
pip install kaggle
kaggle datasets download -d eduardo4jesus/stanford-cars-dataset -p ./data --unzip
```

### 3. Train the model
```bash
python src/train.py \
  --data_dir ./data/stanford_cars \
  --checkpoint_dir ./checkpoints
```

### 4. Run inference on a single image
```bash
python src/inference.py \
  --image path/to/car.jpg \
  --checkpoint ./checkpoints/resnet50_best.pth \
  --meta_path ./data/stanford_cars/car_devkit/devkit/cars_meta.mat \
  --top_k 5
```

Output:
```
Top-5 predictions for: car.jpg
──────────────────────────────────────────────────
  1. BMW Z4 Convertible 2012                         84.3%  █████████████████████████
  2. BMW Z4 Convertible 2011                          8.1%  ██
  3. Audi TT RS Coupe 2012                            3.2%  █
  ...
```

### 5. Launch the Gradio web demo
```bash
python src/app.py \
  --checkpoint ./checkpoints/resnet50_best.pth \
  --meta_path ./data/stanford_cars/car_devkit/devkit/cars_meta.mat \
  --share   # generates a public gradio.live URL
```

---

## 📓 Notebooks

Open in Google Colab for best results (free T4 GPU):

| Notebook | Description |
|---|---|
| `Milestone2_Model_Implementation.ipynb` | Complete training pipeline: data loading, model design, 4-phase training, evaluation, Grad-CAM |
| `Milestone3_Evaluation_Demo.ipynb` | Detailed evaluation, error analysis, and interactive Gradio demo |

---

## ⚠️ Limitations & Future Work

- **Dataset coverage:** Only 196 classes from 1991–2012. Post-2012 cars will be misclassified.
- **Long-tail classes:** ~25 training images per weak class — class-balanced sampling or focal loss would help.
- **Stronger backbones:** EfficientNet-V2, ConvNeXt, or ViT-Base would likely push Top-1 past 90%.
- **Image conditions:** Limited robustness to night-time, heavy occlusion, or unusual angles.

---

## 📚 References

1. Krause et al. "3D Object Representations for Fine-Grained Categorization." ICCV 2013.
2. He et al. "Deep Residual Learning for Image Recognition." CVPR 2016.
3. Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks." ICCV 2017.
4. Kingma & Ba. "Adam: A Method for Stochastic Optimization." ICLR 2015.

---

## 📄 License

This project is for academic use only. The Stanford Cars dataset is subject to its own license terms.
