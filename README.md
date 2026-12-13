
<p align="center">
  <img src="logo.webp" alt="FurniCheck Logo" width="300">
</p>

<h1 align="center">FurniCheck</h1>

<h3 align="center">
Lightweight and Reliable Furniture Damage Detection Using Deep Learning
</h3>

<p align="center">
  <strong>Effat University – Effat College of Engineering</strong><br>
  CS4085 – Deep Learning | Fall 2026 | Group 2
</p>

---

## Project Links

- [Live FurniCheck Application](https://furnicheck.onrender.com/)
- [Watch Research Video](https://drive.google.com/file/d/1_qrZu2hQdq4NmjnZ64csjCEat20s690D/view?usp=sharing)
- [Research Paper](docs/1_Report.pdf)
- [Research Poster](docs/2_Poster.pdf)

---

## Overview

FurniCheck is a lightweight deep learning system designed to assess furniture condition from photographs and support sustainable furniture reuse.

The project investigates complementary pretrained visual representations, knowledge distillation, and uncertainty-aware classification to balance predictive performance, computational efficiency, and reliability.

The proposed system combines knowledge from DINOv2 and CLIP and transfers it into MobileNetV3-Large, enabling efficient inference through a functional web application.

## Key Achievements

| Metric | Result |
|---|---:|
| Reference model accuracy | 93.24% |
| Lightweight model accuracy | 84.84% |
| Lightweight model size | 11.54 MiB |
| Model size reduction | 98.25% |
| CPU inference speed improvement | 51.65x |
| Reference AUROC retained | 92.97% |
| Accuracy on accepted predictions | 87.65% |
| Prediction coverage | 76.58% |

## Research Objectives

- Investigate complementary visual feature fusion using DINOv2 and CLIP.
- Develop a computationally efficient furniture damage classifier.
- Evaluate the effectiveness of knowledge distillation.
- Improve prediction reliability through uncertainty-aware decisions.
- Demonstrate practical deployment through a functional web application.

## Dataset

The dataset contains 1,500 manually collected and labeled furniture images covering three furniture categories: chairs, sofas, and tables.

| Category | Good | Damaged | Total |
|---|---:|---:|---:|
| Chair | 249 | 250 | 499 |
| Sofa | 250 | 250 | 500 |
| Table | 250 | 251 | 501 |
| **Total** | **749** | **751** | **1,500** |

### Dataset Distribution

<p align="center">
  <img src="fugers/preprocessing/fig01_dataset_overview.png" alt="Dataset Distribution" width="90%">
</p>

### Dataset Samples

<p align="center">
  <img src="fugers/preprocessing/fig03_samples.png" alt="Furniture Dataset Samples" width="95%">
</p>

### Data Preprocessing

The preprocessing pipeline includes:

- Duplicate detection and removal.
- Image orientation correction.
- RGB conversion.
- Aspect-ratio-preserving resizing.
- Neutral padding.
- Generation of 224-pixel and 448-pixel image representations.
- Stratified dataset splitting.

| Partition | Images |
|---|---:|
| Training | 1,050 |
| Validation | 228 |
| Reserved test | 222 |
| **Total** | **1,500** |

<p align="center">
  <img src="fugers/preprocessing/fig06_preprocessing_preview.png" alt="Data Preprocessing Examples" width="95%">
</p>

## Methodology

### M0 — Baseline Model

DINOv2-Base extracts global and patch-level visual representations, followed by logistic regression for binary furniture condition classification.

### M1 — Strong Reference Model

DINOv2 and CLIP visual representations are concatenated to produce complementary features for furniture damage recognition.

### M2 — Proposed Lightweight Model

MobileNetV3-Large receives predictive knowledge from the combined reference model through knowledge distillation.

The larger reference encoders are required during training but are not required during deployment.

### Knowledge Distillation Pipeline

```mermaid
flowchart TD
    A[Furniture Photograph] --> B[DINOv2]
    A --> C[CLIP]
    B --> D[Feature Concatenation]
    C --> D
    D --> E[Teacher Predictions]
    A --> F[MobileNetV3-Large Student]
    E --> G[Knowledge Distillation]
    F --> G
    G --> H[Distilled Lightweight Model]
    H --> I[Uncertainty-Aware Decision]
    I --> J[Good]
    I --> K[Damaged]
    I --> L[Further Inspection]
```

The selected training objective combines 30% original-label loss with 70% reference-probability loss.

## Experimental Results

### Main Model Comparison

| Model | Accuracy (%) | F1 | AUROC | Parameters (M) | Size (MiB) | CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|
| M0 — DINOv2 | 93.24 | 0.9309 | 0.9772 | 86.58 | 330.40 | 582.39 |
| M1 — DINOv2 + CLIP | 93.24 | 0.9309 | 0.9780 | 172.78 | 659.29 | 652.43 |
| M2 — Distilled MobileNetV3 | 84.84 ± 1.58 | 0.8455 | 0.9092 | 2.97 | 11.54 | 12.63 |

Lightweight predictive results represent three-seed averages. CPU latency represents prepared-tensor inference rather than complete application response time.

<p align="center">
  <img src="fugers/train/fig13_model_performance_comparison.png" alt="Model Performance Comparison" width="95%">
</p>

### Confusion Matrices

<p align="center">
  <img src="fugers/train/fig11_confusion_matrices.png" alt="Confusion Matrices" width="95%">
</p>

### ROC and Precision-Recall Curves

<p align="center">
  <img src="fugers/train/fig12_roc_pr_curves.png" alt="ROC and Precision-Recall Curves" width="95%">
</p>

### Training and Validation Performance

<p align="center">
  <img src="fugers/train/student_training_validation_loss.png" alt="Training and Validation Loss" width="95%">
</p>

### Knowledge Distillation Ablation

| Configuration | Test Accuracy | Test AUROC |
|---|---:|---:|
| Without knowledge distillation | 81.68% | 0.8974 |
| With knowledge distillation | 84.84% | 0.9092 |

Knowledge distillation improves average lightweight classification accuracy by 3.16 percentage points across three seeds.

For the selected deployment seed, the improvement is 3.60 percentage points.

### Computational Efficiency

Compared with the combined reference architecture, the proposed lightweight model achieves:

- 98.28% reduction in parameter count.
- 98.25% reduction in model storage.
- Approximately 57 times smaller model size.
- Approximately 52 times faster CPU inference.
- Approximately 6 times faster GPU inference.

<p align="center">
  <img src="fugers/train/fig06_model_size_and_latency.png" alt="Model Size and Inference Latency" width="95%">
</p>

### Uncertainty-Aware Classification

Instead of forcing a prediction for every photograph, FurniCheck refers ambiguous predictions for further inspection.

| Metric | Without Referral | With Referral |
|---|---:|---:|
| Accepted images | 222 | 170 |
| Referred images | 0 | 52 |
| Coverage | 100% | 76.58% |
| Accepted accuracy | 82.43% | 87.65% |
| F1 | 0.8312 | 0.8976 |
| Missed damage | 15 | 8 |
| False alarms | 24 | 13 |

<p align="center">
  <img src="fugers/train/fig10_risk_coverage_test.png" alt="Risk-Coverage Analysis" width="85%">
</p>

### Category-Specific Performance

<p align="center">
  <img src="fugers/train/fig14_per_category_performance.png" alt="Category-Specific Performance" width="95%">
</p>

> Figure identifiers follow the original experimental notebooks. Notebook M4 corresponds to the proposed M2 model in the research paper.

## FurniCheck Web Application

FurniCheck integrates the trained lightweight model into a functional web application accessible from desktop and mobile browsers.

**Live application:** [furnicheck.onrender.com](https://furnicheck.onrender.com/)

### Application Features

- User registration and authentication.
- Furniture category selection.
- Furniture photograph upload.
- Automated furniture condition assessment.
- Prediction confidence display.
- Uncertainty-aware inspection recommendations.
- Saved furniture assessments.
- Private inspection history.
- Account and password management.
- Responsive user interface.

### Application Interface

<p align="center">
  <img src="fugers/FurniCheck/11.png" alt="Furniture Inspection Interface" width="18%">
  <img src="fugers/FurniCheck/22.png" alt="Photograph Upload" width="18%">
  <img src="fugers/FurniCheck/33.png" alt="Furniture Assessment" width="18%">
  <img src="fugers/FurniCheck/44.png" alt="Condition Assessment Result" width="18%">
  <img src="fugers/FurniCheck/55.png" alt="Inspection History" width="18%">
</p>

<p align="center">
  <em>FurniCheck mobile interface showcasing furniture inspection,
  photograph upload, condition assessment, and inspection history.</em>
</p>

### Technology Stack

| Component | Technology |
|---|---|
| Deep learning | PyTorch |
| Visual feature extraction | DINOv2, CLIP |
| Lightweight architecture | MobileNetV3-Large |
| Model deployment | ONNX |
| Database | Supabase |
| Image storage | Google Drive |
| Web hosting | Render |

## Research Findings

Complementary feature fusion produced a modest improvement in discrimination, while knowledge distillation improved the performance of the matched lightweight architecture.

The proposed model substantially reduces computational requirements while retaining approximately 93% of the reference model's AUROC.

Uncertainty-aware classification improves accuracy among accepted predictions at the cost of reduced prediction coverage.

## Limitations and Future Work

- Expand the dataset with independent furniture photographs.
- Investigate potential dataset shortcuts.
- Improve lightweight model fine-tuning.
- Investigate category-specific classification errors.
- Explore damage localization.
- Benchmark end-to-end application response time.

## Research Team

| Team Member | Primary Contribution |
|---|---|
| Aya Mohammed | Dataset preparation and organization, deep learning model development, model training, experiments, performance evaluation, application development, and research poster. |
| Afnan Kamel | Research report writing, technical documentation, frontend and backend development, database integration, application testing, deployment, GitHub repository, and research video. |
| Seifeldin Elshiaty | Literature review, investigation of related research, collection of academic papers, and organization of references. |
| Sarah Elshiaty | Research report review, proofreading, and documentation review. |

**Supervisor:** Dr. Naila Marir

**Institution:** Effat University – Effat College of Engineering

## Acknowledgments

This research was conducted as part of the CS4085 Deep Learning course at Effat University.

The project investigates efficient deep learning solutions that support sustainable furniture assessment and reuse.

---

<p align="center">
  <strong>FurniCheck — Intelligent Assessment. Sustainable Reuse.</strong>
</p>
