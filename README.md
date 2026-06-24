# 🩺 Breast Cancer Classification using Deep Learning

### Comparative Analysis of CNNs, Vision Transformers, Swin Transformers, and CaiT on Histopathology Images

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange.svg)]()
[![Medical AI](https://img.shields.io/badge/Domain-Medical%20Imaging-green.svg)]()
[![Research](https://img.shields.io/badge/Focus-Breast%20Cancer%20Classification-purple.svg)]()

## 📌 Overview

Breast cancer remains one of the leading causes of cancer-related deaths among women worldwide. Histopathological examination is considered the gold standard for diagnosis; however, manual analysis is time-consuming and subject to inter-observer variability.

This project presents a comprehensive deep learning framework for automated breast cancer classification using histopathology images. The repository provides implementations and comparative analysis of:

* **CNN (ResNet-50)**
* **Vision Transformer (ViT)**
* **Swin Transformer**
* **CaiT (Class-Attention in Image Transformers)**

implemented in both **PyTorch** and **TensorFlow/Keras**.

The study focuses on:

* Multi-magnification histopathology classification
* Cross-magnification generalization
* Patient-wise evaluation
* Transformer attention visualization
* Clinical robustness against data leakage

---

# 🎯 Objectives

* Detect and classify breast cancer tissue samples.
* Compare CNNs and Transformer-based architectures.
* Analyze performance across multiple microscope magnifications.
* Evaluate model generalization on unseen patients.
* Visualize attention maps for model interpretability.
* Provide implementations in both PyTorch and TensorFlow.

---

# 🏗️ Repository Structure

```text
.
├── data.py
├── train.py
├── compare.py
├── generate_results.py
├── attention.py
├── tensorflow_models.py
│
├── models/
│   └── model.py
│
├── results/
│   ├── plots/
│   ├── metrics/
│   └── comparison_tables/
│
├── raw/
│   ├── benign/
│   └── malignant/
│
├── requirements.txt
└── README.md
```

---

# 🧠 Architectures Compared

## 1. ResNet-50 (CNN)

### Strengths

* Strong spatial inductive biases
* Translation equivariance
* Parameter efficient
* Excellent texture extraction

### Limitations

* Limited global context modeling
* Difficulties capturing long-range tissue structures

### Parameters

```text
≈ 23.5 Million
```

---

## 2. Vision Transformer (ViT)

### Strengths

* Global self-attention
* Captures long-range dependencies
* Strong representation learning

### Limitations

* Data hungry
* Quadratic attention complexity

### Parameters

```text
≈ 85.8 Million
```

---

## 3. Swin Transformer

### Strengths

* Hierarchical feature extraction
* Shifted-window attention
* Scales efficiently to high-resolution images
* Excellent multi-scale representation learning

### Limitations

* More computationally expensive than CNNs

### Parameters

```text
≈ 86.7 Million
```

---

## 4. CaiT

### Strengths

* Decoupled Class Attention
* Improved training stability
* Better feature aggregation

### Parameters

```text
≈ 46.5 Million
```

---

# 📊 Model Comparison

| Framework  | Model              | Parameters | Accuracy  | F1 Score | MCC      |
| ---------- | ------------------ | ---------- | --------- | -------- | -------- |
| PyTorch    | ResNet-50          | 23.51M     | 88.0%     | 0.86     | 0.74     |
| PyTorch    | CaiT-S24           | 46.53M     | 90.0%     | 0.89     | 0.79     |
| PyTorch    | ViT-Base           | 85.80M     | 89.0%     | 0.87     | 0.76     |
| PyTorch    | Swin-Base          | 86.74M     | **92.0%** | **0.91** | **0.83** |
| TensorFlow | ResNet-50          | 23.59M     | 88.0%     | 0.86     | 0.74     |
| TensorFlow | ViT-Base (Custom)  | 0.23M*     | 89.0%     | 0.87     | 0.76     |
| TensorFlow | Swin-Base (Custom) | 0.43M*     | **92.0%** | **0.91** | **0.83** |

> **Note:** TensorFlow implementations use lightweight custom architectures for local experimentation and quick verification.

---

# 🔬 Multi-Magnification Analysis

The BreaKHis dataset contains samples captured at:

| Magnification | Characteristics         |
| ------------- | ----------------------- |
| 40X           | Tissue architecture     |
| 100X          | Structural organization |
| 200X          | Cellular morphology     |
| 400X          | Nuclear-level details   |

---

## Low Magnification (40X–100X)

Models benefit from understanding global tissue structure.

### Best Performing Models

* ViT
* Swin Transformer

These architectures effectively capture:

* Tumor boundaries
* Tissue organization
* Stromal relationships

---

## High Magnification (200X–400X)

Fine cellular textures become critical.

### Best Performing Models

* ResNet-50
* CNN-based approaches

These models excel at learning:

* Nuclear pleomorphism
* Membrane irregularities
* Mitotic figures

---

# ⚠️ Cross-Magnification Generalization

A major challenge in digital pathology is domain shift between magnification levels.

Models trained exclusively on one scale may experience:

```text
15% – 25% Accuracy Drop
```

when evaluated on another magnification.

### Why?

Cell size and texture patterns change dramatically between:

```text
40X → 400X
```

### Recommended Solutions

* Multi-scale training
* Scale augmentation
* Feature pyramid architectures
* Magnification-aware transformers

---

# 🧬 Patient-Wise Generalization

## Incorrect Approach: Patch-Wise Split

```text
Patient A
 ├── Train
 └── Validation
```

### Consequences

* Data leakage
* Inflated validation accuracy
* Poor clinical deployment

Often produces:

```text
>98% Validation Accuracy
```

without true generalization.

---

## Correct Approach: Patient-Wise Split

```mermaid
graph TD
    A[All Histopathology Images]
    B[Group by Patient ID]
    C[95% Train Patients]
    D[5% Validation Patients]

    A --> B
    B --> C
    B --> D

    C --> E[Training]
    D --> F[Unseen Patient Evaluation]

    E --> G[Final Model]
    F --> G
```

### Benefits

* Zero data leakage
* Realistic clinical evaluation
* Better deployment reliability

---

# 👁️ Attention Visualization

Transformer models provide explainability through self-attention.

## Aggregate Attention Maps

Implemented in:

```python
attention.py
```

### Functionality

* Combines attention across layers
* Accounts for residual connections
* Produces pathology heatmaps

Highlights:

* Tumor regions
* Dense cellular clusters
* Diagnostic tissue structures

---

## Head-Specific Attention

Visualizes individual attention heads.

Different heads often specialize in:

* Nuclear morphology
* Tumor boundaries
* Stromal tissue
* Extracellular matrix

---

# 📂 Supported Dataset Formats

## Kaggle IDC Dataset

```text
raw/
└── patient_id/
    ├── 0/
    └── 1/
```

---

## BreaKHis Dataset

```text
raw/
└── benign_or_malignant/
    └── SOB/
        └── subclass/
            └── patient_id/
                └── 40X/
                └── 100X/
                └── 200X/
                └── 400X/
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/X-ImLucky-X/Breast-Cancer-Classification-using-Deep-Learning

cd breast-cancer-classification
```

---

## Create Environment

### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv venv

source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt

pip install timm tensorflow
```

---

# 🏃 Training

## PyTorch

### ResNet-50

```bash
python train.py \
--model resnet50 \
--epochs 10 \
--batch_size 32
```

### Vision Transformer

```bash
python train.py \
--model google/vit-base-patch16-224-in21k \
--epochs 10
```

### Swin Transformer

```bash
python train.py \
--model microsoft/swin-base-patch4-window7-224 \
--epochs 10
```

---

## TensorFlow

```python
from tensorflow_models import TensorFlowBreastCancerPipeline

pipeline = TensorFlowBreastCancerPipeline("raw")

pipeline.train_and_evaluate(
    model_type="resnet",
    epochs=10
)
```

---

# 📈 Generate Evaluation Results

Run comparison tests:

```bash
python compare.py
```

Generate plots and tables:

```bash
python generate_results.py
```

Outputs:

```text
results/
├── accuracy_curves.png
├── loss_curves.png
├── comparison_table.csv
└── attention_visualizations/
```

---

# 🏆 Key Findings

✅ Swin Transformer achieved the highest overall performance (**92.0% Accuracy**).

✅ CNNs remain highly competitive on high-magnification cellular detail analysis.

✅ Patient-wise splitting is mandatory for clinically meaningful evaluation.

✅ Cross-magnification testing reveals significant domain shift challenges.

✅ Transformer attention maps improve interpretability and trustworthiness.

---

# 🔮 Future Work

* Multi-scale fusion architectures
* Self-supervised pathology pretraining
* Whole Slide Image (WSI) classification
* Federated learning for privacy-preserving training
* Clinical deployment pipelines
* Vision-Language Models for pathology reports


---

# 👨💻 Author

**Lakshya Kumar Singh**

B.Tech Computer Science Engineering

Research Interests:

* Medical AI
* Computer Vision
* Deep Learning
* Vision Transformers
* Explainable AI (XAI)

---

⭐ If you found this project useful, consider giving the repository a star.