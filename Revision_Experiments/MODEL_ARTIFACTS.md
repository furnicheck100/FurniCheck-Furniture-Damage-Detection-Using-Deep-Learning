# Model files (not included)

The result archives supplied to create this package contain numeric results, configuration, model selections and cryptographic checksums, but not the newly trained binary checkpoints. The original repository already stores original training artifacts; this supplement does not replace them. No model weights have been fabricated.

The original full fine-tuning output was recorded under D:\FurniCheck_Comment7_FineTuning. The six M6/M7 final checkpoint relative paths, expected SHA-256 values and seed/epoch counts are in 03_MobileNetV3_Full_FineTuning/results/02_test/final_models.csv. The DINOv2-Small output was recorded under D:\FurniCheck_Comment7_DINOv2_Small. Its backbone and LR expected hashes are in 04_DINOv2_Small/results/02_test/small_selection_lock.json. Confirm the actual folders on your machine. If sharing trained weights is permitted, verify their hashes against the locks before publishing them separately. M7 weights have not replaced deployed M4.

The .gitignore deliberately excludes model binary files and photo archives. This package is ready to upload as a numerical evidence supplement without any weights; additional model binaries would need a separate, verified release.
