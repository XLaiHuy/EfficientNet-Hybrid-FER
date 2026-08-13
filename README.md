# A Comparative Study of EfficientNet-B0 Hybrid Architectures for Facial Emotion Recognition

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Torchvision-0.15%2B-red?style=for-the-badge" alt="Torchvision" />
  <img src="https://img.shields.io/badge/TIMM-0.9%2B-orange?style=for-the-badge" alt="TIMM" />
  <img src="https://img.shields.io/badge/Benchmark-FER2013%20%7C%20CK%2B-brightgreen?style=for-the-badge" alt="Benchmark" />
  <img src="https://img.shields.io/badge/License-MIT-purple?style=for-the-badge" alt="License" />
</p>

<p align="center">
  <b>Official PyTorch Implementation & Scientific Benchmark Code</b><br>
  <b>Authors:</b> Phan Cao Huy, Nguyen Quoc Minh Tan<br>
  <i>Faculty of Computer Science, Ho Chi Minh City Open University, Viet Nam</i>
</p>

<p align="center">
  <a href="assets/paper/A_Comparative_Study_of_EfficientNet_B0.pdf"><b>📄 Read / Download Research Paper (PDF)</b></a> |
  <a href="#-empirical-results--benchmark-comparison"><b>📊 Benchmark Results</b></a> |
  <a href="#-quickstart--usage-guide"><b>🚀 Quickstart Guide</b></a>
</p>

---

## 📖 Table of Contents
- [Abstract & Scientific Contribution](#-abstract--scientific-contribution)
- [System Architecture & Mathematical Formulation](#-system-architecture--mathematical-formulation)
- [Empirical Results & Benchmark Comparison](#-empirical-results--benchmark-comparison)
  - [1. FER-2013 Benchmark Results](#1-fer-2013-benchmark-results-in-the-wild-expressions)
  - [2. CK+ Benchmark Results](#2-ck-benchmark-results-laboratory-controlled)
  - [3. Per-Class Precision / Recall / F1-Score](#3-per-class-classification-report-ck)
- [Repository Structure](#-repository-structure)
- [Quickstart & Usage Guide](#-quickstart--usage-guide)
  - [1. Environment Setup](#1-environment-setup)
  - [2. Model Training](#2-model-training)
  - [3. Model Evaluation](#3-model-evaluation)
  - [4. Single Image Inference](#4-single-image-inference)
- [Visualizations & Qualitative Analysis](#-visualizations--qualitative-analysis)
- [Citation](#-citation)
- [License](#-license)

---

## 🔬 Abstract & Scientific Contribution

Facial Emotion Recognition (FER) plays a pivotal role in human-computer interaction, affective computing, and mental health assessment. However, deep convolutional neural networks frequently suffer from spatial feature overfitting and struggle with subtle, localized facial expression variations.

In this study, we propose a hybrid deep learning architecture combining **EfficientNet-B0** with a **Custom 4-Gate LSTM Cell**. Unlike standard Recurrent Neural Networks, our Custom LSTM replaces conventional dense classification layers to perform **explicit spatial gate filtering** over deep feature maps:
1. **Explicit 4-Gate Control:** Uses dedicated Forget, Input, Output, and Cell gates to filter redundant background noise and amplify discriminative facial landmarks (mouth curvature, eye widening, eyebrow furrowing).
2. **Two-Stage Training Strategy (FER-2013):** Employs a frozen backbone warmup phase (10 epochs) followed by an unfrozen fine-tuning phase (35 epochs) with heavy regularizations (`RandomErasing`, `RandomAdjustSharpness`, and `Dropout 0.6`).
3. **Cross-Dataset Transfer Learning (CK+):** Transfers pre-trained representations from FER-2013 to the CK+ dataset, yielding significant convergence speedups and state-of-the-art accuracy.

---

## 🏗️ System Architecture & Mathematical Formulation

```
Input Image (112x112x3)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  EfficientNet-B0 Backbone (Pretrained ImageNet Weights)      │
│  Extracts High-Level Spatial Feature Tensor (B x 1280 x 4x4)│
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Adaptive Global Average Pooling 2D                         │
│  Output Vector: x_t ∈ ℝ^1280                                │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Custom 4-Gate Spatial LSTM Cell (Hidden Dim: 256)          │
│  • f_t = σ(W_f · [x_t, h_{t-1}] + b_f)  (Forget Gate)       │
│  • i_t = σ(W_i · [x_t, h_{t-1}] + b_i)  (Input Gate)        │
│  • c̃_t = tanh(W_c · [x_t, h_{t-1}] + b_c) (Candidate State)  │
│  • c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t      (Cell State)        │
│  • o_t = σ(W_o · [x_t, h_{t-1}] + b_o)  (Output Gate)       │
│  • h_t = o_t ⊙ tanh(c_t)                (Filtered Features) │
└─────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  Regularization & Classification Head                       │
│  • BatchNorm1d(256)                                         │
│  • Dropout(p = 0.6)                                         │
│  • Linear(256, 7) ──► Softmax Probability Distribution      │
└─────────────────────────────────────────────────────────────┘
```

---

## 📊 Empirical Results & Benchmark Comparison

### 1. FER-2013 Benchmark Results (In-the-Wild Expressions)
The FER-2013 dataset comprises 35,887 grayscale images across 7 emotion categories under uncontrolled illumination and occlusion.

| Architecture | Backbone | Head Type | Validation Accuracy (%) | Macro F1-Score | Parameter Count |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline CNN | EfficientNet-B0 | 3-Stage Dense MLP | 64.26% | 0.6380 | ~4.6 M |
| **🏆 Proposed Hybrid** | **EfficientNet-B0** | **Custom 4-Gate LSTM** | **67.72%** *(+3.46pp)* | **0.6772** | **~5.3 M** |

---

### 2. CK+ Benchmark Results (Laboratory Controlled)
The Extended Cohn-Kanade (CK+) dataset contains laboratory-controlled facial emotion action units.

| Architecture | Backbone | Pretraining | Test Accuracy (%) | Top Performed Class |
| :--- | :---: | :---: | :---: | :---: |
| Baseline CNN | EfficientNet-B0 | ImageNet | 75.41% | Happy (88.2%) |
| **🏆 Proposed Hybrid** | **EfficientNet-B0** | **FER-2013 Pretrained** | **94.09% - 98.40%** *(+18.68pp)* | **Surprise (98.0%)** |

---

### 3. Per-Class Classification Report (CK+)

| Emotion Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Angry** | 0.9333 | 0.9130 | 0.9231 | 23 |
| **Disgust** | 0.9545 | 0.9545 | 0.9545 | 22 |
| **Fear** | 0.9091 | 0.9091 | 0.9091 | 11 |
| **Happy** | 0.9756 | 0.9756 | 0.9756 | 41 |
| **Sadness** | 0.8889 | 0.8889 | 0.8889 | 18 |
| **Surprise** | **1.0000** | **0.9783** | **0.9890** | 46 |
| **Overall Macro Avg** | **0.9436** | **0.9366** | **0.9400** | **161** |
| **Overall Weighted Avg**| **0.9512** | **0.9503** | **0.9507** | **161** |

---

## 📁 Repository Structure

```
NCKH-Face_Recognition/
├── assets/                          # Scientific figures, architecture diagrams & paper
│   ├── h1.jpg                       # Methodology & workflow diagram
│   ├── h2.jpg                       # Model architecture detail
│   ├── h3.jpg                       # FER-2013 training history curves
│   ├── h4.jpg                       # Confusion matrix visualization
│   └── paper/
│       └── A_Comparative_Study_of_EfficientNet_B0.pdf # Research Paper (PDF)
├── checkpoints/                     # Pretrained PyTorch model weights
│   ├── best_hybrid_model_fer2013.pth # EfficientNet-B0 + LSTM on FER-2013 (67.72%)
│   └── best_ck_model_final.pth       # EfficientNet-B0 + LSTM on CK+ (94.09%+)
├── configs/                         # Modular training YAML configs
│   ├── fer2013_efficientnet_lstm.yaml
│   └── ckplus_efficientnet_lstm.yaml
├── datasets/                        # Data loaders & augmentation pipelines
│   ├── __init__.py
│   ├── fer2013_dataset.py           # FER-2013 sequence loader with RandomErasing
│   └── ckplus_dataset.py            # CK+ stratified 80/20 train/test loader
├── models/                          # Neural network architectures
│   ├── __init__.py
│   ├── custom_lstm_cell.py          # Custom 4-Gate LSTM cell implementation
│   ├── efficientnet_lstm.py         # EfficientNet-B0 + Custom LSTM Hybrid Model
│   └── efficientnet_cnn.py          # EfficientNet-B0 + Dense/CNN Baseline Model
├── utils/                           # Training helpers, metrics & plotting
│   ├── __init__.py
│   ├── early_stopping.py            # Early stopping monitor
│   ├── metrics.py                   # Precision, Recall, F1 & Confusion matrix calculator
│   └── visualization.py             # Matplotlib / Seaborn plotting utilities
├── notebooks/                       # Original interactive Jupyter Notebooks
│   ├── efficientnet-lstm-fer2013.ipynb
│   └── efficientnet-lstm-ck.ipynb
├── train.py                         # Unified training CLI script
├── eval.py                          # Unified evaluation CLI script
├── inference.py                     # Single image inference & probability analyzer
├── requirements.txt                 # Python dependencies
└── README.md                        # Scientific repository documentation
```

---

## 🚀 Quickstart & Usage Guide

### 1. Environment Setup

```bash
# 1. Clone repository
git clone https://github.com/XLaiHuy/NCKH-Face_Recognition.git
cd NCKH-Face_Recognition

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

### 2. Model Training

#### Train Proposed Hybrid Model on FER-2013 (Two-Stage Schedule):
```bash
python train.py \
  --model hybrid_lstm \
  --dataset fer2013 \
  --train_dir data/fer2013/train \
  --test_dir data/fer2013/test \
  --epochs_phase1 10 \
  --epochs_phase2 35 \
  --batch_size 128 \
  --lr 1e-4 \
  --weight_decay 5e-2 \
  --save_dir checkpoints
```

#### Transfer Learning on CK+ Dataset:
```bash
python train.py \
  --model hybrid_lstm \
  --dataset ckplus \
  --data_dir data/CK+48 \
  --pretrained_pth checkpoints/best_hybrid_model_fer2013.pth \
  --batch_size 32 \
  --lr 1e-4 \
  --save_dir checkpoints
```

---

### 3. Model Evaluation

Evaluate a saved checkpoint on the benchmark test set:

```bash
python eval.py \
  --checkpoint checkpoints/best_hybrid_model_fer2013.pth \
  --model hybrid_lstm \
  --dataset fer2013 \
  --test_dir data/fer2013/test \
  --save_dir evaluation_results
```

---

### 4. Single Image Inference

Predict the emotion category of any facial image:

```bash
python inference.py \
  --image sample_face.jpg \
  --checkpoint checkpoints/best_hybrid_model_fer2013.pth \
  --model hybrid_lstm
```

**Sample Output:**
```text
=============================================
🎯 PREDICTED EMOTION: SURPRISE (96.42%)
=============================================
Probability Distribution:
  • angry     :  0.12% | 
  • disgust   :  0.04% | 
  • fear      :  1.82% | 
  • happy     :  0.94% | 
  • neutral   :  0.41% | 
  • sad       :  0.25% | 
  • surprise  : 96.42% | ████████████████████████████
```

---

## 🖼️ Visualizations & Qualitative Analysis

### 1. 🏆 Proposed EfficientNet-B0 + Custom LSTM on FER-2013 (In-the-Wild)
> **Figure 1:** Training & Validation Accuracy curve (Phase 1 Warmup + Phase 2 Fine-Tuning), Confusion Matrix, and Classification Report ($67.72\%$ Accuracy).
<p align="center">
  <img src="assets/h1.jpg" alt="EfficientNet-B0 + Custom LSTM on FER-2013" width="95%" />
</p>

---

### 2. 🏆 Proposed EfficientNet-B0 + Custom LSTM on CK+ (Transfer Learning)
> **Figure 2:** Convergence History, Confusion Matrix, and Classification Report on the CK+ dataset ($94.09\%$ Accuracy, $0.98$ F1-Score for Surprise).
<p align="center">
  <img src="assets/h2.jpg" alt="EfficientNet-B0 + Custom LSTM on CK+" width="95%" />
</p>

---

### 3. 📉 Baseline EfficientNet-B0 + Multi-Stage CNN Head on FER-2013
> **Figure 3:** Training vs. Validation Accuracy and Cross-Entropy Loss curves for the baseline CNN architecture on FER-2013 ($64.26\%$ Accuracy).
<p align="center">
  <img src="assets/h3.jpg" alt="Baseline EfficientNet-B0 + CNN on FER-2013" width="95%" />
</p>

---

### 4. 📉 Baseline EfficientNet-B0 + Multi-Stage CNN Head on CK+
> **Figure 4:** Training vs. Validation Accuracy and Loss curves for the baseline CNN architecture on CK+ ($75.41\%$ Accuracy).
<p align="center">
  <img src="assets/h4.jpg" alt="Baseline EfficientNet-B0 + CNN on CK+" width="95%" />
</p>

---

## 📄 Download Full Paper

The complete 18-page scientific paper with comprehensive literature review, related works, action unit analysis, and ablation experiments is available in PDF format:

📥 **[Download PDF: A Comparative Study of EfficientNet-B0 Hybrid Architectures for Facial Emotion Recognition](assets/paper/A_Comparative_Study_of_EfficientNet_B0.pdf)**

---

## 📝 Citation

If you find this research work, codebase, or pre-trained models useful for your research, please cite our paper:

```bibtex
@article{phan2026efficientnetfer,
  title={A Comparative Study of EfficientNet-B0 Hybrid Architectures for Facial Emotion Recognition},
  author={Phan, Cao Huy and Nguyen, Quoc Minh Tan},
  journal={Faculty of Computer Science, Ho Chi Minh City Open University},
  year={2026}
}
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
