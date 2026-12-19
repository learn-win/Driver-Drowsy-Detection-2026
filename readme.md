<div align="center">

# Video-Based Driver Drowsiness Detection: The VBFL Pipeline

**A Lightweight Spatiotemporal Transformer Architecture for Real-Time Driver Fatigue Analysis and Edge Deployment**

*Research Project carried out under the guidance of **Dr. Shymala Gowri Selvaganapathy**, Assistant Professor, PSG College of Technology*

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/Deployment-ONNX%20%7C%20Raspberry%20Pi-005CED?logo=onnx&logoColor=white)](https://onnx.ai/)
[![Dataset](https://img.shields.io/badge/Dataset-YawDD%20(40%20Subjects%20%7C%20171%20Videos)-4B8BBE)](#2-dataset-specification-yawdd)
[![Validation](https://img.shields.io/badge/Validation-5--Fold%20Stratified%20Group%20K--Fold-2E7D32)](#5-experimental-protocol--pipeline)

[Repository](https://github.com/learn-win/Driver-Drowsy-Detection-2026) · [Results & Confusion Matrix](#8-results-learning-curves--confusion-matrix) · [Related Research](#9-related-research) · [Citation](#12-citation--references)

</div>

---

## Abstract

This repository presents **VBFL** (*Video-Based Fatigue Learning*), an end-to-end, real-time driver drowsiness detection pipeline inspired by spatial-projection and multi-head attention frameworks for key facial features. Rather than processing raw video frames through computationally heavy 3D-CNNs, VBFL extracts four continuous indicators per frame—Eye Aspect Ratio (**EAR**), Mouth Aspect Ratio (**MAR**), **Head Tilt**, and **PERCLOS**—using the `dlib` 68-point facial landmark predictor, then models temporal dynamics over **16-frame sliding windows** (0.8 s at 20 FPS). Evaluated on a strictly filtered subset of the **YawDD** dataset (**40 unique subjects, 171 videos**) using **subject-independent 5-Fold Stratified Group K-Fold Cross-Validation**, class-weighted binary cross-entropy (`pos_weight`), and **video-level majority voting**, the pipeline is further quantized via **Open Neural Network Exchange (ONNX)** for **Raspberry Pi** edge inference.

**Keywords:** `driver drowsiness detection` · `driver fatigue monitoring` · `YawDD dataset` · `PyTorch Transformer` · `VBFLLFA` · `spatiotemporal modeling` · `facial landmarks` · `EAR` · `MAR` · `PERCLOS` · `Stratified Group K-Fold` · `ONNX quantization` · `Raspberry Pi` · `edge AI` · `ADAS`

---

## Table of Contents

- [Abstract](#abstract)
- [1. Project Overview](#1-project-overview)
- [2. Dataset Specification (YawDD)](#2-dataset-specification-yawdd)
- [3. Mathematical Feature Engineering](#3-mathematical-feature-engineering)
- [4. VBFL Model Architecture](#4-vbfl-model-architecture)
- [5. Experimental Protocol & Pipeline](#5-experimental-protocol--pipeline)
- [6. Class Imbalance & Training Mechanics](#6-class-imbalance--training-mechanics)
- [7. Edge Quantization & Deployment](#7-edge-quantization--deployment)
- [8. Results, Learning Curves & Confusion Matrix](#8-results-learning-curves--confusion-matrix)
- [9. Related Research](#9-related-research)
- [10. Installation & Reproducibility](#10-installation--reproducibility)
- [11. Directory Structure](#11-directory-structure)
- [12. Citation & References](#12-citation--references)
- [13. Academic Supervision & Contact](#13-academic-supervision--contact)

---

## 1. Project Overview

Driver fatigue is a leading contributor to traffic accidents, making low-latency, deployable monitoring systems an important component of Advanced Driver Assistance Systems (ADAS). Existing pixel-based video architectures (such as 3D-CNNs or heavy ViT backbones) often incur substantial memory and compute overhead that hinders deployment on embedded automotive hardware.

This research implementation explores a decoupled, two-stage spatiotemporal approach:

1. **Spatial Feature Extraction:** Compresses each RGB frame into four interpretable, low-dimensional geometric fatigue indicators using facial landmarks.
2. **Temporal Sequence Modeling:** Feeds sequential feature windows into a compact Multi-Head Self-Attention Transformer encoder (**VBFL**) capable of distinguishing transient actions (blinks, normal speech) from sustained fatigue cues (yawning, microsleeps).

**Key Research Contributions:**
- Compact `[16, 4]` temporal representation designed for low-latency CPU/edge inference without raw pixel backbones.
- Leak-free evaluation protocol using **subject-grouped 5-Fold Stratified Group K-Fold** cross-validation across 40 unseen-subject splits.
- Window-to-video decision aggregation via **majority voting** to stabilize frame-level predictions.
- Documented end-to-end quantization and edge-deployment workflow (**PyTorch → ONNX → Raspberry Pi**).

---

## 2. Dataset Specification (YawDD)

Experiments are conducted on the **Yawning Detection Dataset (YawDD)** (Abtahi et al., *ACM MMSys 2014*), a public dashboard-camera benchmark capturing real-world driver behavior under varying demographics and camera placements.

### Raw Dataset vs. Filtered Experimental Cohort

| Attribute | Raw YawDD Dataset | Filtered VBFL Cohort |
| :--- | :--- | :--- |
| **Video Subsets** | Two subsets (under-mirror and dashboard camera angles), diverse ethnicities, with/without glasses | `FemaleNoGlasses` and `MaleNoGlasses` only |
| **Total Videos** | Over 350 `.AVI` videos | **171 videos** |
| **Unique Subjects** | Multiple drivers (raw multi-session recordings) | **40 unique subjects** |
| **Resolution / Frame Rate** | 640 × 480 RGB, 30 FPS | Normalized to **20 FPS** during extraction |
| **Behavioral Categories** | Normal driving, talking/singing, yawning (`TalkingYawning`) | Binary mapped (`Alert` vs. `Drowsy`) |
| **Storage Size** | ~5.1 GB | Feature-compressed CSV (`temporal_features.csv`) |
| **Licensing & Usage** | Restricted to non-commercial research use (per official YawDD terms) | Non-commercial research reproduction only |

### Filtering & Quality Control

To maintain landmark reliability and consistent per-subject sample density:
- **Occlusion/Demographic Isolation:** Only `FemaleNoGlasses` and `MaleNoGlasses` subsets are retained to reduce eye-landmark detection failures from glare or eyewear frames.
- **Minimum Session Threshold:** Subjects with fewer than **3 recorded sessions** are excluded to support balanced subject-level grouping and cross-validation.

### Binary Label Mapping

Raw behavioral annotations are binarized for drowsiness classification:

| Target Class | Label Name | Raw YawDD States Included | Filtered Cohort Support |
| :---: | :---: | :--- | :---: |
| **0** | **Alert** | `Normal`, `Talking` | **108 videos** |
| **1** | **Drowsy** | `Yawning`, `TalkingYawning` | **63 videos** |

---

## 3. Mathematical Feature Engineering

Each frame is processed with the `dlib` **68-point facial landmark predictor** to compute four continuous behavioral indicators:

1. **Eye Aspect Ratio (EAR)** — quantifies vertical eyelid closure relative to horizontal eye width to capture blinks and microsleeps:

   $$\text{EAR} = \frac{\lVert p_2 - p_6 \rVert + \lVert p_3 - p_5 \rVert}{2\lVert p_1 - p_4 \rVert}$$

   where $p_1, \ldots, p_6$ denote the 2D landmark coordinates of the eye contour (horizontal corners $p_1, p_4$; upper/lower lid pairs $p_2, p_6$ and $p_3, p_5$).

2. **Mouth Aspect Ratio (MAR)** — measures vertical mouth opening relative to horizontal mouth width to differentiate normal speech from sustained yawning across consecutive frames.

3. **Head Tilt (Pose Angle)** — computes the roll angle in degrees from the line connecting the left and right eye centers ($\theta = \operatorname{atan2}(\Delta y, \Delta x) \times \frac{180}{\pi}$), helping capture head-drop events associated with drowsiness.

4. **PERCLOS (Percentage of Eye Closure)** — tracks the rolling proportion of recent frames in which the driver's EAR falls below a critical closure threshold (typically `0.25`).

### Temporal Sliding Window Formulation

Individual frames cannot reliably separate a brief blink or spoken syllable from drowsiness. Extracted frame vectors are therefore grouped using a **Sliding Window Algorithm**:

| Parameter | Value | Description |
| :--- | :---: | :--- |
| **Window Length** | `16 frames` | Number of consecutive frames per sequence |
| **Normalized Sampling Rate** | `20 FPS` | Standardized via OpenCV during ingestion |
| **Temporal Duration** | `0.8 seconds` | Continuous real-world window represented by one sample |
| **Input Tensor Shape** | `[Batch_Size, 16, 4]` | Sequence of 4 continuous features per time step |

---

## 4. VBFL Model Architecture

**VBFL** (*Video-Based Fatigue Learning*) is a custom PyTorch Transformer encoder inspired by the spatial-projection and multi-head attention design of **VBFLLFA** (Yang et al., *IEEE T-ITS 2024*) and the foundational Transformer encoder (Vaswani et al., *NeurIPS 2017*), streamlined for compact multivariate facial-landmark time series.

| Stage | Module / Layer | Input Shape | Output Shape | Purpose |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **CSP Layer (Spatial Projection)** — trainable `Linear` projection | `[B, 16, 4]` | `[B, 16, 32]` | Maps raw 4D facial geometry into a 32-dimensional embedding space |
| **2** | **Transformer Encoder** — Multi-Head Self-Attention (`4` heads, `2` layers) | `[B, 16, 32]` | `[B, 16, 32]` | Captures temporal dependencies across all 16 frames simultaneously (e.g., slow sustained yawns vs. rapid speech) |
| **3** | **Global Average Pooling (GAP)** | `[B, 16, 32]` | `[B, 32]` | Aggregates temporal representations into a single sequence summary vector to reduce overfitting to specific time steps |
| **4** | **Classification Head (MLP)** — `LayerNorm` → `Linear(64)` → `ReLU` → `Dropout(0.5)` → `Linear(1)` | `[B, 32]` | `[B, 1]` | Regularized projection to a single raw classification logit |
| **5** | **Decision Rule** — implicit Sigmoid + threshold `0.5` | `[B, 1]` | `{0, 1}` | Assigns binary sequence label (`0 = Alert`, `1 = Drowsy`) |

---

## 5. Experimental Protocol & Pipeline

```mermaid
flowchart LR
    A[YawDD Raw Videos\n350+ .AVI Files] --> B[Subset & Session Filter\n40 Subjects / 171 Videos]
    B --> C[OpenCV 20 FPS +\ndlib 68-Landmark Extraction]
    C --> D[temporal_features.csv\nEAR, MAR, Tilt, PERCLOS]
    D --> E[Sliding Window\n16 Frames = 0.8 s]
    E --> F[5-Fold Stratified\nGroup K-Fold by subject_id]
    F --> G[StandardScaler Fit on\nTrain Fold Only]
    G --> H[VBFL Transformer Training\npos_weight BCE + Early Stopping]
    H --> I[Video-Level Aggregation\nMajority Vote by Video_ID]
    I --> J[Metrics, Learning Curves\n& Confusion Matrix]
```

### Stage Details

1. **Data Ingestion:** Authenticates via the Kaggle API, retrieves and extracts YawDD dynamically, and parses directory paths via regular expressions to recover `subject_id`, demographic group, and behavioral labels.
2. **Feature Extraction:** Normalizes video streams to `20 FPS` using OpenCV, runs `dlib` landmark detection per frame, computes `EAR`, `MAR`, `Head Tilt`, and `PERCLOS`, and serializes the extracted dataset to `temporal_features.csv`.
3. **Subject-Independent Cross-Validation:** Employs **5-Fold Stratified Group K-Fold** grouped strictly by `subject_id`. This prevents identity leakage across splits by ensuring frames from the same driver do not appear in both training and validation partitions, measuring generalization to unseen faces.
4. **Leak-Free Feature Scaling:** Fits `StandardScaler` (Z-score normalization) exclusively on the training fold before transforming validation sequences, keeping larger-scale features (e.g., Head Tilt degrees) from dominating small-magnitude ratios (e.g., EAR).
5. **Video-Level Aggregation (Post-Processing):** Groups 16-frame window predictions by `Video_ID` and applies **Majority Voting** to assign a single final prediction (`Alert` or `Drowsy`) per video.

---

## 6. Class Imbalance & Training Mechanics

Because normal/alert driving sequences naturally outnumber drowsy/yawning sequences (108 Alert vs. 63 Drowsy videos in the filtered cohort), unweighted binary cross-entropy encourages majority-class bias.

- **Weighted Loss (`pos_weight`):** Computes the negative-to-positive sample ratio ($N_{\text{neg}} / N_{\text{pos}}$) per fold and supplies it as `pos_weight` to PyTorch's `BCEWithLogitsLoss`, increasing the penalty for missed drowsy windows (false negatives).
- **Optimization & Scheduling:** Trains with the `Adam` optimizer and `ReduceLROnPlateau` learning-rate scheduler.
- **Regularization & Stopping:** Applies `Dropout(0.5)` in the MLP head and **Early Stopping** (`patience = 8`) based on validation performance stagnation.

---

## 7. Edge Quantization & Deployment

To evaluate embedded feasibility beyond desktop GPU training, the trained PyTorch VBFL model was exported and quantized using **Open Neural Network Exchange (ONNX)** and deployed on a **Raspberry Pi**.

| Deployment Variant | Runtime | Quantization | Reported Accuracy | Status |
| :--- | :--- | :---: | :---: | :--- |
| **PyTorch Baseline (Desktop/GPU)** | PyTorch (FP32) | None | **61.40%** *(fold-level)* / **57.89%** *(video CM)* | Evaluated on 5-Fold Stratified Group K-Fold |
| **Edge Deployment Benchmark** | ONNX Runtime on Raspberry Pi | Quantized ONNX | **~58%** | Baseline edge benchmark; closely matches video-level FP32 baseline |

> **Research Note:** Retaining ~58% accuracy on Raspberry Pi ONNX inference closely tracks the aggregated video-level confusion-matrix accuracy (57.89%), indicating that the primary performance bottleneck lies in cross-subject generalization rather than severe quantization degradation. Future edge experiments will log per-operator quantization sensitivity, model footprint (MB), and inference latency (FPS).

---

## 8. Results, Learning Curves & Confusion Matrix

### 8.1 Training & Validation Learning Curves (5-Fold Average on YawDD)

<p align="center">
  <img src="docs/loss_accuracy_graph.png" alt="VBFL Average Loss and Accuracy Across 5 Folds on YawDD over 20 Epochs" width="90%">
</p>

**Key Observations from Learning Curves:**
- **Training Convergence:** Average training loss decreases smoothly from **~0.88** (Epoch 1) to **~0.51** (Epoch 20), while training accuracy rises from **~64%** to **~82%**.
- **Cross-Subject Generalization Gap:** Average validation loss increases steadily from **~1.00** to **~1.70** while validation accuracy plateaus between **~57% and ~62.5%** (peaking near Epoch 16). Under strict subject-independent splitting (40 subjects), this divergence reflects classic subject-specific overfitting and highlights the need for stronger regularization, data augmentation, or larger multi-dataset cohorts in future iterations.

---

### 8.2 Classification Metrics & Confusion Matrix (YawDD)

<p align="center">
  <img src="docs/confusion_matrix_metrics.png" alt="VBFL YawDD Classification Metrics Table and Confusion Matrix" width="90%">
</p>

#### Per-Class Performance Summary

| Class | Precision | Recall | F1-Score | Support (Videos) |
| :--- | :---: | :---: | :---: | :---: |
| **Alert (Class 0)** | `0.7250` | `0.5370` | `0.6170` | `108` |
| **Drowsy (Class 1)** | `0.4505` | `0.6508` | `0.5325` | `63` |
| **Overall Reported Accuracy** | — | — | — | **`61.40%`** *(CM: `99 / 171 = 57.89%`)* |

#### Aggregated Confusion Matrix Counts (`N = 171` Videos)

| Actual \ Predicted | Predicted **Alert** | Predicted **Drowsy** | Total |
| :--- | :---: | :---: | :---: |
| **Actual Alert** | **58** *(TN)* | **50** *(FP)* | `108` |
| **Actual Drowsy** | **22** *(FN)* | **41** *(TP)* | `63` |
| **Total** | `80` | `91` | **`171`** |

#### Error Analysis
- **Sensitivity Priority (`pos_weight` effect):** The model achieves higher recall on the **Drowsy** class (**65.08%**, catching 41 of 63 drowsy videos) than on the **Alert** class (**53.70%**), which aligns with safety-critical ADAS objectives where missed fatigue events (False Negatives = 22) carry higher risk than false alarms.
- **False Positive Driver (FP = 50):** Expressive talking or singing in YawDD frequently elevates **MAR** and facial motion, causing Alert-Talking sequences to be misclassified as Drowsy (`Drowsy Precision = 0.4505`). Incorporating longer temporal windows (> 0.8 s) or lip-velocity derivatives is a direct next step to separate speech from sustained yawning.

---

## 9. Related Research

This pipeline builds directly upon landmark-based spatiotemporal drowsiness detection literature and benchmark dataset standards:

| Work | Modality / Features | Temporal / Spatial Model | Dataset(s) | Key Comparison to VBFL |
| :--- | :--- | :--- | :--- | :--- |
| **VBFL Pipeline (This Work)** | `EAR`, `MAR`, `Head Tilt`, `PERCLOS` (`dlib` 68-pt) | CSP Linear Projection + 2-Layer, 4-Head Transformer Encoder + GAP + MLP | YawDD (40 subjects, 171 videos) | Ultra-lightweight 4D geometric stream, strict 5-Fold Stratified Group K-Fold, majority voting, ONNX Raspberry Pi deployment |
| **Yang et al. (2024) — VBFLLFA** (*IEEE T-ITS*) | Facial landmarks + local eye/mouth image regions | Common Spatial Pattern (CSP) spatial filtering + TB-MHA (Multi-Head Attention) + Center Loss | VBDDD, YawDD, NTHU-DDD | Reference architecture inspiring our CSP projection and multi-head attention design; VBFLLFA also fuses local visual patches and center-loss regularization |
| **Abtahi et al. (2014) — YawDD** (*ACM MMSys*) | RGB dashboard & under-mirror video | Benchmark dataset & baseline yawning detection | YawDD (350+ videos) | Foundational benchmark dataset providing multi-demographic talking, normal, and yawning driving sequences |
| **Vaswani et al. (2017)** (*NeurIPS*) | Sequence embeddings | Multi-Head Self-Attention Transformer | Sequence transduction benchmarks | Foundational attention mechanism enabling parallel temporal modeling across the 16-frame window |

---

## 10. Installation & Reproducibility

### Prerequisites

- **Python** `3.8+`
- **CUDA-capable GPU** (recommended for cross-validation training)
- **CMake** and a **C++ compiler** (required to build `dlib`)
- **Kaggle API credentials** (`kaggle.json`) for automated YawDD download

### Environment Setup

```bash
# Clone the repository
git clone [https://github.com/learn-win/Driver-Drowsy-Detection-2026.git](https://github.com/learn-win/Driver-Drowsy-Detection-2026.git)
cd Driver-Drowsy-Detection-2026

# Install core training and evaluation dependencies
pip install opencv-python dlib pandas numpy scikit-learn matplotlib seaborn torch torchvision

# Optional: ONNX export and edge inference dependencies
pip install onnx onnxruntime
```

---

## 11. Directory Structure

```text
Driver-Drowsy-Detection-2026/
├── data/
│   └── temporal_features.csv           # Extracted per-frame EAR, MAR, Head Tilt, PERCLOS features
├── docs/
│   ├── loss_accuracy_graph.png         # 5-fold training/validation loss & accuracy curves
│   └── confusion_matrix_metrics.png    # YawDD confusion matrix & per-class metrics
├── src/                                # Ingestion, feature extraction, VBFL model & training scripts
├── models/                             # Saved PyTorch checkpoints & exported ONNX artifacts
├── requirements.txt                    # Dependency specification
└── README.md                           # Research documentation
```

---

## 12. Citation & References

### Citing This Repository

If you build upon the **VBFL** pipeline, feature extraction workflow, or evaluation protocol, please cite:

```bibtex
@software{ardhanarieswarar2026vbfl,
  author       = {Ardhanarieswarar A},
  title        = {Video-Based Drowsiness Detection: The VBFL Pipeline},
  year         = {2026},
  publisher    = {GitHub},
  institution  = {PSG College of Technology},
  note         = {Supervised by Dr. Shymala Gowri Selvaganapathy},
  url          = {[https://github.com/learn-win/Driver-Drowsy-Detection-2026](https://github.com/learn-win/Driver-Drowsy-Detection-2026)}
}
```

### Dataset & Literature References

1. **YawDD Dataset Paper:**
   S. Abtahi, M. Omidyeganeh, S. Shirmohammadi, and B. Hariri, *"YawDD: A Yawning Detection Dataset,"* in *Proceedings of the 5th ACM Multimedia Systems Conference (MMSys '14)*, Singapore, Mar. 2014, pp. 24–28. DOI: [`10.1145/2557642.2563678`](https://doi.org/10.1145/2557642.2563678)

   ```bibtex
   @inproceedings{abtahi2014yawdd,
     author    = {Abtahi, Shabnam and Omidyeganeh, Mona and Shirmohammadi, Shervin and Hariri, Behnoosh},
     title     = {YawDD: A Yawning Detection Dataset},
     booktitle = {Proceedings of the 5th ACM Multimedia Systems Conference (MMSys '14)},
     year      = {2014},
     pages     = {24--28},
     address   = {Singapore},
     publisher = {ACM},
     doi       = {10.1145/2557642.2563678}
   }
   ```

2. **Reference Model Architecture Paper (VBFLLFA — CSP + Multi-Head Attention):**
   L. Yang, H. Yang, H. Wei, Z. Hu, and C. Lv, *"Video-Based Driver Drowsiness Detection With Optimised Utilization of Key Facial Features,"* in *IEEE Transactions on Intelligent Transportation Systems*, vol. 25, no. 7, pp. 6938–6950, Jul. 2024. DOI: [`10.1109/TITS.2023.3346054`](https://doi.org/10.1109/TITS.2023.3346054)

   ```bibtex
   @article{yang2024videobased,
     author  = {Yang, Lie and Yang, Haohan and Wei, Henglai and Hu, Zhongxu and Lv, Chen},
     title   = {Video-Based Driver Drowsiness Detection With Optimised Utilization of Key Facial Features},
     journal = {IEEE Transactions on Intelligent Transportation Systems},
     year    = {2024},
     volume  = {25},
     number  = {7},
     pages   = {6938--6950},
     month   = jul,
     doi     = {10.1109/TITS.2023.3346054}
   }
   ```

3. **Foundational Transformer Architecture:**
   A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin, *"Attention Is All You Need,"* in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

   ```bibtex
   @inproceedings{vaswani2017attention,
     author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
     title     = {Attention Is All You Need},
     booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
     volume    = {30},
     year      = {2017}
   }
   ```

---

## 13. Academic Supervision & Contact

- **Mentor / Research Guide:** **Dr. Shymala Gowri Selvaganapathy**, Assistant Professor, PSG College of Technology
- **Author:** **Ardhanarieswarar A**, B.Tech Information Technology, PSG College of Technology
  - **GitHub:** [github.com/learn-win](https://github.com/learn-win)
  - **LinkedIn:** [linkedin.com/in/ardhanarieswarar-a-6a818925a](https://www.linkedin.com/in/ardhanarieswarar-a-6a818925a/)
  - **Email:** [ardhanarieswarara@gmail.com](mailto:ardhanarieswarara@gmail.com)
