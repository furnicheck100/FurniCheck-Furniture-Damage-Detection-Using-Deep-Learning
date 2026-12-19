
<p align="center">
  <img src="logo.jpg" alt="FurniCheck Logo" width="300">
</p>

---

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
- [Revision Experiments and Reproducibility Results](Revision_Experiments/README.md)

> The linked report, poster and video may reflect the original study. The revised model identifiers, experimental results and reproducibility records are provided below and in the revision experiments folder.

---

## Overview

FurniCheck is a lightweight deep learning system designed to assess furniture condition from photographs and support sustainable furniture reuse.

The project compares pretrained visual representations and evaluates knowledge distillation and uncertainty-aware classification to balance predictive performance, computational efficiency, and reliability.

The system uses a DINOv2 + CLIP reference model as a distillation teacher. Fusion is evaluated as an ablation and does not establish a meaningful recognition advantage over DINOv2 alone. The deployed application uses the frozen distilled MobileNetV3-Large student (M4) with an uncertainty-aware referral policy (M5). The fully fine-tuned distilled student (M7) is the preferred compact research candidate, not the currently deployed model.

## Key Achievements

| Metric | Result |
|---|---:|
| Reference model accuracy (M0 and M1) | 93.24% |
| Deployed lightweight model accuracy (M4, three-seed mean) | 84.84% |
| Deployed lightweight model size (M4) | 11.54 MiB |
| Model size reduction (M4 vs M1) | 98.25% |
| CPU inference speed improvement (M4 vs M1, Series A) | 67.27x |
| Test AUROC (M1 → M4) | 0.9780 → 0.9092 |
| Above-chance AUROC retained (M4 vs M1) | 85.6% |
| Preferred compact research candidate (M7) test accuracy | 86.94% |
| M7 test AUROC | 0.9447 |
| M7 model size | 11.53 MiB |
| M7 median CPU latency | 11.28 ms |
| Accuracy on accepted predictions (M5) | 87.65% |
| Prediction coverage (M5) | 76.58% |

## Research Objectives

- Evaluate DINOv2 and CLIP feature fusion as a comparative ablation.
- Develop a computationally efficient furniture damage classifier.
- Evaluate the effectiveness of knowledge distillation.
- Improve prediction reliability through uncertainty-aware decisions.
- Demonstrate practical deployment through a functional web application.

## Dataset

All authors collected 1,503 photographs through automated web scraping using Google Images. The first author assigned good or damaged labels, and all authors reviewed labels and discussed ambiguous cases. After removing three exact duplicates, the dataset contains 1,500 labeled furniture images covering chairs, sofas, and tables. Reliance on one primary labeler may introduce annotation bias; an independent second-annotator agreement check remains future work. Photograph redistribution rights are unverified. The additional 60-image evaluation uses a separate web-scraped collection, but underlying source independence is not established. The [revision dataset metadata](Revision_Experiments/08_Dataset_Metadata/) provides image IDs and labels.

| Category | Good | Damaged | Total |
|---|---:|---:|---:|
| Chair | 249 | 250 | 499 |
| Sofa | 250 | 250 | 500 |
| Table | 250 | 251 | 501 |
| **Total** | **749** | **751** | **1,500** |

### Dataset Distribution

<p align="center">
  <img src="FurniCheck_photos/fig01_dataset_overview.png" alt="Dataset Distribution" width="90%">
</p>

### Dataset Samples

<p align="center">
  <img src="FurniCheck_photos/fig03_samples.png" alt="Furniture Dataset Samples" width="95%">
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
  <img src="FurniCheck_photos/fig06_preprocessing_preview.png" alt="Data Preprocessing Examples" width="95%">
</p>

## Methodology

### M0 — Baseline Model

DINOv2-Base extracts global and patch-level visual representations, followed by logistic regression for binary furniture condition classification.

### M1 — Strong Reference Model

DINOv2 and CLIP visual representations are concatenated to produce complementary features for furniture damage recognition.

### M2–M8 — Controlled model comparisons

| Model | Description |
|---|---|
| M2 | Adaptive fusion |
| M3 | Frozen MobileNetV3-Large without knowledge distillation |
| M4 | Frozen MobileNetV3-Large with knowledge distillation (deployed model) |
| M5 | M4 with uncertainty-aware referral (decision policy, not a separate trained classifier) |
| M6 | Fully fine-tuned MobileNetV3-Large without knowledge distillation |
| M7 | Fully fine-tuned MobileNetV3-Large with knowledge distillation (preferred compact research candidate) |
| M8 | DINOv2-Small with logistic regression |

Distilled MobileNetV3-Large students receive predictive knowledge from the combined reference model. The larger reference encoders are required during distillation training but are not required during deployment.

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
    G --> H[M4 - Deployed Distilled Model]
    H --> I[M5 - Uncertainty-Aware Decision]
    I --> J[Good]
    I --> K[Damaged]
    I --> L[Further Inspection]
```

The selected training objective combines 30% original-label loss with 70% reference-probability loss.

## Experimental Results

### Main Model Comparison

| Model | Accuracy (%) | F1 | AUROC | Parameters (M) | Size (MiB) | CPU median ms (IQR) |
|---|---:|---:|---:|---:|---:|---:|
| M0 — DINOv2-Base | 93.24 | 0.9309 | 0.9772 | 86.58 | 330.40 | 637.21 (7.09) |
| M1 — DINOv2 + CLIP | 93.24 | 0.9309 | 0.9780 | 172.78 | 659.29 | 749.31 (8.20)* |
| M2 — Adaptive fusion | 93.24 | 0.9309 | 0.9766 | 172.90 | 659.74 | 743.66 (11.47)* |
| M3 — Frozen, no KD | 81.68 | 0.8154 | 0.8974 | 2.97 | 11.54 | 11.16 (0.20)* |
| M4 — Frozen, KD | 84.84 | 0.8455 | 0.9092 | 2.97 | 11.54 | 11.14 (0.37)* |
| M6 — Full, no KD | 84.83 | 0.8490 | 0.9274 | 2.97 | 11.53 | 11.24 (0.14) |
| M7 — Full, KD | 86.94 | 0.8668 | 0.9447 | 2.97 | 11.53 | 11.28 (0.12) |
| M8 — DINOv2-Small | 91.89 | 0.9182 | 0.9653 | 22.06 | 84.24 | 187.11 (5.62) |

Student predictive metrics are three-seed means; M2 uses the selected checkpoint. CPU latency summarizes ten independent benchmark sessions. * indicates Series A; unmarked values indicate Series B. M0's median in Series A was 639.23 ms. These measurements represent prepared-tensor inference, not complete application response time. M5 is a referral policy and is evaluated separately below.

### Confusion Matrices

<p align="center">
  <img src="Revision_Experiments/07_Paper_Figures/figures/Figure_03_Confusion_Matrices_Matplotlib.png" alt="Confusion Matrices" width="95%">
</p>

### ROC and Precision-Recall Curves

The following plot is retained from the original experimental run and does not include the later fully fine-tuned and DINOv2-Small comparisons.

<p align="center">
  <img src="FurniCheck_photos/fig12_roc_pr_curves.png" alt="ROC and Precision-Recall Curves" width="95%">
</p>

### Training and Validation Performance

<p align="center">
  <img src="Revision_Experiments/07_Paper_Figures/figures/Figure_04_Training_Loss_Matplotlib.png" alt="Training and Validation Loss" width="95%">
</p>

### Knowledge Distillation Ablation

| Configuration | Test Accuracy | Test AUROC |
|---|---:|---:|
| M3 — Frozen without knowledge distillation | 81.68% | 0.8974 |
| M4 — Frozen with knowledge distillation | 84.84% | 0.9092 |
| M6 — Fully fine-tuned without knowledge distillation | 84.83% | 0.9274 |
| M7 — Fully fine-tuned with knowledge distillation | 86.94% | 0.9447 |

For the frozen students, the observed mean accuracy difference is +3.16 percentage points across three seeds. The paired AUROC gain is +0.0118 on the reserved test set and +0.0030 in development, where the confidence interval includes zero.

For the selected deployment seed, the accuracy improvement is 3.60 percentage points. The fully fine-tuned students show a paired test AUROC gain of +0.0173 and a validation gain of +0.0121; the validation confidence interval includes zero. Distillation gains are not consistently established across evaluation splits.

### Computational Efficiency

Compared with the combined reference architecture, the proposed lightweight model achieves:

- 98.28% reduction in parameter count (58 times fewer parameters for M4 than M1).
- 98.25% reduction in model storage (57 times smaller file).
- Approximately 67 times faster median CPU inference (M4 vs M1 in Series A).
- Approximately 6 times faster GPU inference (single reported medians, without a spread).

The matched frozen student M3 has a median CPU latency of 11.16 ms (IQR 0.20), compared with 11.14 ms (IQR 0.37) for M4. Their identical architectures and overlapping session variability provide no evidence of a distillation-specific speed advantage.

<p align="center">
  <img src="Revision_Experiments/07_Paper_Figures/figures/Figure_05_CPU_Benchmark.png" alt="Model Size and Inference Latency" width="95%">
</p>

### Uncertainty-Aware Classification

Instead of forcing a prediction for every photograph, FurniCheck refers ambiguous predictions for further inspection. The following results concern the selected M4 deployment checkpoint and M5 policy, not M7.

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
  <img src="FurniCheck_photos/fig10_risk_coverage_test.png" alt="Risk-Coverage Analysis" width="85%">
</p>

### Category-Specific Performance

<p align="center">
  <img src="FurniCheck_photos/fig14_per_category_performance.png" alt="Category-Specific Performance" width="95%">
</p>

> Canonical model identifiers are M0–M8 as defined above. Retained original-run plots and archived notebook metadata may use historical naming or omit later models. The revised paper and [revision experiments](Revision_Experiments/README.md) use the canonical identifiers.

Chairs had the lowest accuracy (75.68%) and accounted for eight of 15 missed damaged images. The [Grad-CAM and error analysis](Revision_Experiments/02_GradCAM_and_Error_Analysis/) contains the numerical audit and standalone saliency maps. On the separate 60-image evaluation set, M4 achieved 93.33% accuracy at its deployed threshold and M5 achieved 93.88% accepted accuracy at 81.67% coverage. Source independence is unverified; M6–M8 were not evaluated on that set.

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
  <img src="FurniCheck_photos/11.png" alt="Furniture Inspection Interface" width="18%">
  <img src="FurniCheck_photos/22.png" alt="Photograph Upload" width="18%">
  <img src="FurniCheck_photos/33.png" alt="Furniture Assessment" width="18%">
  <img src="FurniCheck_photos/44.png" alt="Condition Assessment Result" width="18%">
  <img src="FurniCheck_photos/55.png" alt="Inspection History" width="18%">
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

DINOv2 alone and DINOv2 + CLIP achieved the same test accuracy (93.24%) and F1 (0.9309); their AUROC differed by only 0.0008. Feature fusion did not establish a meaningful recognition advantage. Knowledge distillation improved observed performance on the reserved test set, but its development and validation gains were uncertain.

The deployed student M4 substantially reduces computational requirements, with a test AUROC of 0.9092 versus 0.9780 for M1 (85.6% above-chance retention, below the original 90% target). The fully fine-tuned distilled M7 achieved a test AUROC of 0.9447 and is the preferred compact research candidate, not the deployed model.

Uncertainty-aware classification improves accuracy among accepted predictions at the cost of reduced prediction coverage.

## Limitations and Future Work

- The hypotheses were revised after observing results, and an unknown number of the 222 reserved test images was inspected in preliminary experiments. Findings remain exploratory.
- Evaluate photographs from a documented independent source; the additional 60-image set does not establish source independence.
- Investigate potential dataset shortcuts, including padding-free crop controls.
- Independently validate and calibrate M7 before deployment. M7's validation BCE was used for early stopping, and the validation set also informed model selection.
- Extend the category-specific error analysis, especially for chairs.
- Explore damage localization.
- Benchmark end-to-end application response time.
- Confirm photograph redistribution rights and assess independent annotation agreement.

See [reproduction instructions](Revision_Experiments/REPRODUCE.md) and [revision results](Revision_Experiments/README.md).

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
