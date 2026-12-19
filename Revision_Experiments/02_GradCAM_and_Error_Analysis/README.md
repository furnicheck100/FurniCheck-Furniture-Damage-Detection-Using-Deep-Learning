# Grad-CAM and error analysis (Comments 6 and 10)

The historical selected M4 checkpoint is audited using the final spatial feature stage and CPU batch-one forward passes. The original run and heatmaps-only export are preserved separately; their summaries report 221/222 decision agreement with saved historical predictions. The supplied standalone maps are individually normalized. The maps do not establish causal reliance on furniture or background.

`results/chair_missed_damage.csv` and `results/category_error_summary.csv` are derived from original_numeric/gradcam_per_image.csv, using saved historical outcomes at the selected deployment threshold. There are eight saved chair false negatives out of 15 missed damages overall. No original photographs, overlays, or local photo cards are included because redistribution rights are unverified.
