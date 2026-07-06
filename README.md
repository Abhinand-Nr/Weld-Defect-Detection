# 🔧 AI-Based Weld Defect Detection & Quality Certification System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.58-red?logo=streamlit)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1+CUDA-ee4c2c?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)

**An AI-driven computer vision system for automated weld defect detection, classification, and industrial quality certification.**

[Live Demo](#deployment) · [Dataset](#dataset) · [Results](#results) · [Installation](#installation)

</div>

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Dataset Description](#dataset-description)
- [Project Architecture](#project-architecture)
- [Workflow Diagram](#workflow-diagram)
- [Installation Guide](#installation-guide)
- [Training Instructions](#training-instructions)
- [Testing & Inference](#testing--inference)
- [Results](#results)
- [Sample Predictions](#sample-predictions)
- [Model Metrics](#model-metrics)
- [Future Improvements](#future-improvements)
- [References](#references)

---

## 🔴 Problem Statement

Manual weld inspection is a labour-intensive, time-consuming, and error-prone process that relies heavily on the skill and subjective judgement of a trained inspector. In safety-critical industries such as naval shipbuilding, oil and gas pipelines, aerospace, and structural construction, undetected weld defects can lead to catastrophic structural failure with loss of life and infrastructure.

This project addresses that problem by building an **end-to-end automated AI inspection pipeline** capable of:
- Detecting weld defects with a confidence score in real-time
- Classifying the defect type among 8 industrial defect categories
- Applying domain-specific safety rules to issue a Pass/Fail quality certificate
- Generating a downloadable PDF compliance report per weld specimen

---

## 🎯 Project Objectives

1. Train a YOLOv8 object detection model on a real-world labeled weld defect dataset
2. Achieve a practical mAP@0.5 score on the validation set
3. Build an automated quality certification pipeline based on industrial standards (AWS D1.1 / ISO 5817)
4. Deploy an interactive web application using Streamlit for real-time weld inspection

---

## 📦 Dataset Description

| Property | Value |
|---|---|
| **Total Images** | 2,991 |
| **Total Annotated Instances** | 3,750 |
| **Annotation Format** | YOLO (normalized bounding boxes) |
| **Number of Classes** | 8 |
| **Image Format** | JPEG (.jpg) |
| **Average Image Resolution** | 653.7 × 635.0 pixels |
| **Train Split** | 2,093 images (70%) |
| **Validation Split** | 448 images (15%) |
| **Test Split** | 450 images (15%) |

### Defect Class Distribution

| Class | Instances | % | Severity |
|---|---|---|---|
| Spatter | 1,003 | 26.75% | Low |
| Undercut | 613 | 16.35% | High |
| Porosity | 532 | 14.19% | Medium |
| Overlap | 501 | 13.36% | Medium |
| Lack of Fusion | 420 | 11.20% | **Critical** |
| Crack | 319 | 8.51% | **Critical** |
| Slag Inclusion | 228 | 6.08% | High |
| Burn Through | 134 | 3.57% | **Critical** |

---

## 🏗️ Project Architecture

```
weld_defect_detection/
├── .streamlit/
│   └── config.toml          # Streamlit cloud deployment config
├── src/
│   ├── app.py               # Streamlit web dashboard & UI
│   ├── certifier.py         # Quality certification engine + PDF reports
│   ├── train.py             # Baseline model training (YOLOv8 Nano)
│   ├── train_optimized.py   # Optimized training (YOLOv8 Small, AdamW)
│   ├── evaluate.py          # Validation metrics (mAP, Precision, Recall)
│   ├── inspect_dataset.py   # Dataset integrity checker
│   └── split_dataset.py     # 70/15/15 Train-Val-Test partitioner
├── data.yaml                # YOLOv8 dataset configuration
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## 🔄 Workflow Diagram

```
Raw Dataset (2,991 Images + YOLO Labels)
           │
           ▼
   ┌───────────────────┐
   │  Dataset Inspection│  → Verify integrity, class distribution
   │  (inspect_dataset) │
   └────────┬──────────┘
            │
            ▼
   ┌───────────────────┐
   │  Dataset Splitting │  → 70% Train / 15% Val / 15% Test
   │  (split_dataset)  │
   └────────┬──────────┘
            │
            ▼
   ┌───────────────────┐
   │  YOLOv8 Training  │  → Transfer Learning from COCO pre-trained weights
   │  (train_optimized)│  → 50 Epochs, AdamW, Mosaic + MixUp Augmentations
   └────────┬──────────┘
            │
            ▼
   ┌───────────────────┐
   │  Model Evaluation │  → Precision, Recall, F1, mAP@0.5, Confusion Matrix
   │  (evaluate.py)    │
   └────────┬──────────┘
            │
            ▼
   ┌───────────────────┐
   │  Inference +      │  → Run on unseen test image
   │  Certification    │  → Apply AWS D1.1 / ISO 5817 safety rules
   │  (certifier.py)   │  → Generate Pass/Fail PDF Certificate
   └────────┬──────────┘
            │
            ▼
   ┌───────────────────┐
   │  Streamlit App    │  → Upload → Detect → Certify → Download PDF
   │  (app.py)         │
   └───────────────────┘
```

---

## ⚙️ Installation Guide

### Prerequisites
- Python 3.12+
- NVIDIA GPU with CUDA support (recommended) or CPU
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/weld-defect-detection.git
cd weld-defect-detection
```

### 2. Create Virtual Environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
# For GPU (CUDA 12.1) — Recommended
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install all other packages
pip install -r requirements.txt
```

### 4. Prepare Your Dataset
Place your YOLO-format dataset with the following structure:
```
data/
└── raw/
    ├── IMAGES/   ← All weld images (.jpg)
    └── LABEL/    ← All annotation files (.txt) + classes.txt
```

Then run the splitting script:
```bash
python src/split_dataset.py
```

---

## 🏋️ Training Instructions

### Baseline Training (YOLOv8 Nano — Fast Verification)
```bash
python src/train.py
```
- Model: `yolov8n.pt` (3M parameters)
- Epochs: 30
- Duration: ~14 minutes on RTX 4050

### Optimized Training (YOLOv8 Small — Better Performance)
```bash
python src/train_optimized.py
```
- Model: `yolov8s.pt` (11M parameters)
- Epochs: 50
- Optimizer: AdamW
- Duration: ~42 minutes on RTX 4050

Trained weights are saved to `runs/detect/weld_defect_optimized/weights/best.pt`

---

## 🧪 Testing & Inference

### Run Validation Metrics
```bash
python src/evaluate.py
```
Outputs per-class Precision, Recall, F1-Score, mAP@0.5, and mAP@0.5:0.95.

### Launch Web Application
```bash
streamlit run src/app.py
```
Open `http://localhost:8501` in your browser.

---

## 📊 Results

### Baseline vs. Optimized Model Comparison

| Metric | YOLOv8 Nano (30 Epochs) | YOLOv8 Small (50 Epochs) | Improvement |
|---|---|---|---|
| **Precision** | 32.2% | 36.4% | +4.2% |
| **Recall** | 24.4% | 31.7% | +7.3% |
| **F1-Score** | 27.8% | 34.0% | +6.2% |
| **mAP@0.5** | 21.3% | 27.1% | +5.8% |
| **mAP@0.5:0.95** | 8.38% | 11.2% | +2.82% |
| **Training Time** | 14 mins | 42 mins | — |
| **Model Size** | 6.2 MB | 22.5 MB | — |

### Per-Class mAP@0.5 (Optimized Model)

| Class | mAP@0.5 | Notes |
|---|---|---|
| burn_through | 49.2% | Best performing — visually distinct |
| porosity | 30.3% | Rounded blob shape helps detection |
| overlap | 29.4% | Jagged boundary improves with more data |
| lack_of_fusion | 27.2% | Challenging — needs more labeled samples |
| crack | 29.4% | Thin linear feature — hardest to detect |
| undercut | 21.1% | Subtle groove — needs higher resolution |
| spatter | 23.6% | Many small dots — localization challenge |
| slag_inclusion | 6.56% | Needs more data — only 228 instances |

---

## 🖼️ Sample Predictions

*(Upload sample prediction images to `assets/` folder and reference here)*

---

## 📐 Industrial Compliance Standards Applied

The Quality Certification engine applies rules based on **AWS D1.1 Structural Welding Code** and **ISO 5817 Quality Level B**:

| Defect | Acceptance Criterion | System Logic |
|---|---|---|
| Crack | Zero-tolerance | Immediate **FAIL** |
| Lack of Fusion | Zero-tolerance | Immediate **FAIL** |
| Burn Through | Zero-tolerance | Immediate **FAIL** |
| Porosity | Cumulative area ≤ 1% of weld | **FAIL** if > 1% |
| Undercut / Overlap / Slag | ≤ 15% of weld dimension | **FAIL** if box > 15% |
| Spatter | Cosmetic — must be cleaned | Warning if count > 5 |

---

## 🚀 Future Improvements

1. **More Training Data** — Collect and annotate additional weld images, especially for minority classes (slag inclusion, burn through) to improve recall
2. **Larger Model** — Upgrade to YOLOv8 Medium or YOLOv8 Large for higher mAP
3. **100+ Epoch Training** — Extended training with learning rate scheduling for better convergence
4. **Severity Score** — Replace binary Pass/Fail with a 0–100 Quality Score based on defect density and severity weighting
5. **Real-Time Video Inspection** — Integrate webcam or video feed for live conveyor belt inspection
6. **ONNX Export** — Export to ONNX format for cross-platform edge deployment (Raspberry Pi, Jetson Nano)
7. **REST API** — Wrap the certifier in a FastAPI backend for integration into factory MES/ERP systems
8. **Data Augmentation** — Explore Copy-Paste augmentation to synthetically increase minority class representation

---

## 📚 References

1. Jocher, G. et al. (2023). **Ultralytics YOLOv8**. https://github.com/ultralytics/ultralytics
2. Redmon, J. et al. (2016). **You Only Look Once: Unified, Real-Time Object Detection**. CVPR 2016.
3. American Welding Society. **AWS D1.1 Structural Welding Code — Steel**. 2020 Edition.
4. International Organization for Standardization. **ISO 5817: Welding — Fusion-welded joints in steel — Quality levels for imperfections**. 2014.
5. Lin, T.Y. et al. (2017). **Feature Pyramid Networks for Object Detection**. CVPR 2017.

---

## 👤 Author

**Abhinav** — 2nd Year Computer Science Student  
Project developed as an independent portfolio project demonstrating end-to-end AI/ML engineering skills.

---

*Built with ❤️ using YOLOv8, PyTorch, and Streamlit*
