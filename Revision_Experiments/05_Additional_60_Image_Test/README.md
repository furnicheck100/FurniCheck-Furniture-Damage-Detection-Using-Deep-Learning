# Additional 60-image evaluation

The reported evaluation uses the separate collection in `D:\External_Test_Real`. All six category-condition groups contain 10 images. Two perceptual matches to the primary dataset were flagged during an initial scan; the team replaced the candidates before inference. The final scan reported no exact raw-file or prepared-pixel matches and no dHash candidates (Hamming distance ≤4). These checks screen duplicates but do not establish independence of source websites or of physical furniture items.

The team described the images as photographs collected via automated web scraping. Original site URLs and reuse permissions were not supplied with the result archive. Complete `source_provenance_template.csv` before claiming independent-source validation or redistributing the photographs. No photograph files are included here.

The locked M0–M4 selected checkpoints (M3/M4 seed 42) and M5 policy were evaluated using the GPU at batch size one. No training or threshold tuning was performed. M6–M8 were not evaluated on this additional set. Confidence intervals use 2,000 stratified image bootstrap replicates and are conditional on the sample and fixed checkpoints.

## Results
| Model | Accuracy (0.50) | F1 | AUROC |
|---|---:|---:|---:|
| M0 | 95.00% | 0.9492 | 0.9922 |
| M1 | 95.00% | 0.9492 | 0.9956 |
| M2 | 96.67% | 0.9667 | 0.9900 |
| M3 | 93.33% | 0.9355 | 0.9700 |
| M4 | 91.67% | 0.9206 | 0.9667 |

At the deployed threshold of 0.48, M4 achieved 93.33% accuracy and detected all 30 damaged images, with four false alarms. M5 accepted 49/60 images (81.67% coverage), of which 46 were correct (93.88%). Eleven images were referred; three false alarms and no missed damage remained among accepted cases. In this sample M4 did not outperform M3 at the shared 0.50 threshold.

The prior 60-image run is excluded and is not used in these results. All 60 raw and prepared-pixel hashes differ from that collection, and none of the previously flagged image hashes are present. See `verification_summary.json`. The prior private archive preserves its audit records.

For public release, the relative_path column has been removed from the manifest, prediction table and provenance template. Use image IDs and raw SHA-256 hashes to join with the locally retained original; no labels, numeric predictions, or hashes were changed.
