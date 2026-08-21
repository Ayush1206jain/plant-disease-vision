# VisionServe

> **End-to-end plant disease classification**: PyTorch transfer learning → FastAPI REST API → Docker → Cloud deployment.

---

## Overview

VisionServe trains CNN models on the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) to classify leaf images into **38 disease/healthy categories** across 14 crop species. The trained model is exposed via a FastAPI inference service, containerised with Docker, and deployed to the cloud.

**Why this dataset?**  
~54,000 images across 38 classes — large enough to tell a real ML story, small enough to train on a laptop GPU in a few hours. The mild class imbalance gives genuine interview discussion material around WeightedRandomSampler and class-weighted loss.

---

## Pipeline

```
PlantVillage Dataset
       ↓
Preprocessing + Augmentation (torchvision.transforms)
       ↓
Transfer Learning
       ├── ResNet18
       └── EfficientNet-B0
       ↓
Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
       ↓
Best Model (+ optional Grad-CAM)
       ↓
FastAPI Inference Service (POST /predict, GET /health)
       ↓
Docker Container
       ↓
Cloud Deployment → Live REST API
```

---

## Project Structure

```
VisionServe/
├── data/                       # Raw dataset (not tracked in git)
├── models/                     # Saved model checkpoints
├── notebooks/
│   └── explore_dataset.py      # Day 1 exploration & pipeline smoke-test
├── reports/                    # Generated plots, metrics CSVs
├── src/
│   ├── dataset.py              # PlantVillageDataset, splits, DataLoaders
│   ├── model.py                # ResNet-18 factory with fine-tuning modes
│   ├── train.py                # Training loop (Day 2)
│   ├── evaluate.py             # Evaluation & confusion matrix (Day 3/4)
│   └── utils.py                # Seed setter, dataset inspector, visualisers
├── api/                        # FastAPI inference service (Day 5/6)
├── daily_progress/             # Day-by-day progress notes & interview prep
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd VisionServe
pip install -r requirements.txt
```

### 2. Download the dataset

Download [PlantVillage from Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) and extract it so your layout looks like:

```
dataset/
└── PlantVillage/
    ├── Apple___Apple_scab/
    ├── Apple___Black_rot/
    └── ...
```

### 3. Explore the dataset (Day 1)

```bash
python notebooks/explore_dataset.py --data_root dataset/PlantVillage
```

This will print class distribution, flag any imbalance, display sample images, verify DataLoader shapes, and confirm the model forward pass.

---

## Daily Progress

| Day | Focus | Status |
|-----|-------|--------|
| 1 | Dataset pipeline, transforms, model setup | ✅ Done |
| 2 | Training loop, ResNet-18 baseline | 🔜 Next |
| 3–4 | EfficientNet-B0, evaluation, Grad-CAM | ⬜ |
| 5–6 | FastAPI inference service | ⬜ |
| 7 | Docker + cloud deployment | ⬜ |
| 8 | README + documentation | ⬜ |
| 9 | Interview preparation | ⬜ |

---

## Model Details *(populated after Day 2)*

| | ResNet-18 | EfficientNet-B0 |
|---|---|---|
| Accuracy | — | — |
| F1-score | — | — |
| Model size | ~45 MB | ~21 MB |
| Inference latency | — | — |

---

## API *(populated after Day 5)*

**GET /health**
```json
{ "status": "healthy", "model": "resnet18", "version": "1.0" }
```

**POST /predict** — `multipart/form-data`, field `image`
```json
{ "class": "Tomato___Early_blight", "confidence": 0.94 }
```

---

## Resume Positioning

> Built an end-to-end computer vision inference system that trains and compares transfer-learning models (ResNet18, EfficientNet-B0) in PyTorch, exposes the best model through a FastAPI REST API, containerises it with Docker, and deploys it as a live cloud service — selecting the final model on accuracy/latency trade-offs, not accuracy alone.
