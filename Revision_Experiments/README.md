# FurniCheck — revision experiments

Research follow-up for the FurniCheck furniture-condition classifier (December 2026). This folder supplements the original locked training run `a7f0b042185200cc9ee9255d`. It does not replace the training pipeline, change historical predictions, or modify the deployed application.

> **Additional evaluation:** The reported 60-image test uses the separately collected dataset in `D:\External_Test_Real`. No images overlap the excluded earlier 60-image run by raw or prepared-pixel hash. Source URLs were not supplied; underlying source independence remains unverified. See [the evaluation record](05_Additional_60_Image_Test/README.md).

## Experiments and evidence

| Folder | Purpose | Main evidence |
|---|---|---|
| [01_CPU_Benchmark](01_CPU_Benchmark/) | Comment 4: repeated CPU benchmark | Ten sessions, raw timings, session medians and IQR |
| [02_GradCAM_and_Error_Analysis](02_GradCAM_and_Error_Analysis/) | Comments 6 and 10: shortcut audit and chair errors | 222 per-image records, numeric summaries, eight missed chair damages, standalone saliency maps |
| [03_MobileNetV3_Full_FineTuning](03_MobileNetV3_Full_FineTuning/) | Comment 7: fully train M6/M7 | Protocol, selections, histories, predictions, confidence intervals |
| [04_DINOv2_Small](04_DINOv2_Small/) | Comment 7: cheaper strong model M8 | Development grid, locked selection, test results, CPU benchmark including M6/M7 |
| [05_Additional_60_Image_Test](05_Additional_60_Image_Test/) | Comment 6: additional-image evaluation | Manifest, duplicate screening, predictions, metrics, provenance template |
| [06_Training_Loss_Figure](06_Training_Loss_Figure/) | Latest Figure 4 (frozen and full students) | Original loss log, updated four-panel plot, numerical aggregation and script |
| [07_Paper_Figures](07_Paper_Figures/) | Latest shareable paper figures | Exact Figures 2–5, confusion-matrix plotting code and vector PDFs |
| [08_Dataset_Metadata](08_Dataset_Metadata/) | IDs, conditions and original splits | 1,500 primary IDs and labels, 60 additional IDs and labels |
| [09_Original_Run_Evidence](09_Original_Run_Evidence/) | Historical ablation and referral evidence | Displayed notebook table extracts, estimator code and provenance |

## Consistent model IDs

| ID | Model |
|---|---|
| M0 | DINOv2-Base + logistic regression |
| M1 | DINOv2-Base + CLIP concatenation + logistic regression |
| M2 | Adaptive fusion |
| M3 | Frozen MobileNetV3-Large, no KD |
| M4 | Frozen MobileNetV3-Large, with KD |
| M5 | M4 with uncertainty-aware referral (decision policy, not another trained model) |
| M6 | Fully fine-tuned MobileNetV3-Large, no KD (Full_noKD) |
| M7 | Fully fine-tuned MobileNetV3-Large, with KD (Full_KD) |
| M8 | Frozen DINOv2-Small + logistic regression (DINOv2_Small) |

Older output metadata sometimes uses obsolete report IDs. Keep archived metadata intact and use the canonical IDs above in future reporting.

## Key findings

- M0 and M1 have identical original reserved-test accuracy (93.24%) and F1 (0.9309). Fusion has no established recognition advantage.
- Repeated CPU timings: M3 median 11.16 ms, IQR 0.20; M4 median 11.14 ms, IQR 0.37. Identical architectures; no KD-specific speed benefit.
- M6 and M7 both train 2,972,913 parameters. Historical test mean AUROC: 0.9274 and 0.9447 respectively (three seeds). Their paired validation AUROC difference is +0.0121 with a CI that includes zero; their paired historical test difference is +0.0173.
- M8 historical test AUROC 0.9653; 22.06M parameters, 84.24 MiB, median CPU 187.11 ms (IQR 5.62). In the same follow-up benchmark, M0 took 637.21 ms.
- M4's selected saved deployment predictions show chairs at 75.68% accuracy and eight of 15 missed damages. Saliency is qualitative, not a causal test.
- Historical reserved test images were inspected during early work; the exact count is unknown. All such follow-ups are exploratory. The additional 60-image test evaluates M0–M4 and M5; source independence is not established.
- Additional-set M4 accuracy is 91.67% at threshold 0.50 and 93.33% at 0.48. M5 accepted accuracy is 93.88% at 81.67% coverage. M6–M8 were not evaluated on that set.

## Scientific reporting notes

- M7 is the strongest compact MobileNetV3-Large research candidate; M4 remains deployed. All reported M5 referral, Grad-CAM and chair-error analysis concern M4, not M7.
- M7 early stopping used validation hard-label BCE. The same validation split informed checkpoint selection, so validation AUROC may be optimistic. No independent source validation of M7 has been performed.
- The M2–M1 development AUROC difference of -0.0021 is the paired pooled out-of-fold estimate, not the difference of rounded mean fold AUROCs (-0.0009). These are different estimands.
- The M0 CPU medians (639.23 ms and 637.21 ms) are from separate benchmark series. GPU timing is reported as a single median without spread.
- The 60-image test is additional validation only, not verified independent-source validation. The preceding collection is excluded. No crop-control result or second-annotator kappa has been produced.
- The original photograph-source URLs, reuse permissions, precise search terms and collection dates remain undocumented. Do not claim the original repository is photo-free: review its existing dataset archives separately.

## Reproduction

See [REPRODUCE.md](REPRODUCE.md) for prerequisites and commands. The supplied scripts depend on the original locked run, original preprocessed dataset and model weights/caches. The new checkpoint files were not part of the uploaded numerical bundles; their expected hashes are listed in the checkpoint locks. See MODEL_ARTIFACTS.md for locations and limitations. Keep these local and obtain permissions before releasing images or weights. Results are already present and can be inspected without any training. This is an evidence supplement for the existing repository, not a standalone turnkey training environment.

Use `python verify_bundle.py` to check the delivered files against the manifest and verify the key sample/session counts. This verifies packaging integrity, not an independent replication of training.

## Publication and data policy

This package contains no original dataset photos, photographic overlays, external-set images, model binaries, raw data archives, credentials, or prior draft PDFs. Only standalone Grad-CAM heatmaps and figures without source photographs are included. Original scraped filenames were removed from three additional-set CSVs to avoid revealing contact or address information. All sample IDs, labels, hashes and numerical predictions are unchanged. Review the original repository separately for previously uploaded datasets; this archive does not grant redistribution rights or remove existing files. Original numeric result fields are preserved. The pre-existing archive omitted machine hostnames; the public additional-set CSVs omit their relative_path column. The new figure and metadata artifacts are derived from recorded evidence. Derived error tables, plotting code and verification records are explicitly identified. Do not redistribute source images or overlays without appropriate permission.

Original training, feature caches and checkpoint integrity should be maintained in their existing locations. Keep regenerated artifacts separate from the original results.
