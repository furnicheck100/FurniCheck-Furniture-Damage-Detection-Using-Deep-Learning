# Reproduce the revision experiments (Windows PowerShell)

The original run is read-only. These are local re-execution commands, not steps required to view or upload the saved results.

The recorded environment used Python 3.11.9, torch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.4.6, transformers 5.27.0, scikit-learn 1.9.1, joblib 1.6.0 and Pillow 13.0.0. Other dependencies include threadpoolctl; plotting requires pandas and matplotlib. See the experiment environment JSONs. The original CPU was an Intel Core i9-9900K; training used an RTX 3060 Ti with CUDA 12.8. Use the existing benchmark environment if possible.

Open PowerShell in this folder, then set the paths (edit to suit your machine):

```powershell
$py = "D:\FurniCheck_Benchmark_Env\Scripts\python.exe"
$run = "D:\Furniture_Damage_Detection_Training\runs\a7f0b042185200cc9ee9255d"
$data = "D:\Furniture_Damage_Detection_Preprocessed"
$out = "D:\FurniCheck_Reproduction"
New-Item -ItemType Directory -Force $out | Out-Null
& $py --version
& $py .\verify_bundle.py
```

## CPU benchmark

```powershell
& $py .\01_CPU_Benchmark\scripts\FurniCheck_CPU_Benchmark.py --root $run --preprocessed $data --output "$out\cpu" --check
& $py .\01_CPU_Benchmark\scripts\FurniCheck_CPU_Benchmark.py --root $run --preprocessed $data --output "$out\cpu" --sessions 10 --warmup 30 --repeats 100 --threads 4
```

Run on an otherwise idle machine. Compare medians of sessions rather than one timing. Model loading and image I/O are excluded.

## Grad-CAM (no training)

```powershell
& $py .\02_GradCAM_and_Error_Analysis\scripts\FurniCheck_GradCAM_Heatmaps_Only.py --root $run --preprocessed $data --output "$out\gradcam" --check
& $py .\02_GradCAM_and_Error_Analysis\scripts\FurniCheck_GradCAM_Heatmaps_Only.py --root $run --preprocessed $data --output "$out\gradcam"
```

The archived v2 script also generates local photo cards. Do not publish its photo overlays without verified permission. CPU batch-one and historical saved decisions agreed on 221/222 images; maps explain the CPU pass.

## Full fine-tuning

Run only if reproducing training intentionally; not needed for the archived numbers. Use fresh output. Train and lock all six checkpoints before test evaluation.

```powershell
$full = "$out\full_finetuning"
& $py .\03_MobileNetV3_Full_FineTuning\scripts\FurniCheck_Comment7_FineTune.py --root $run --preprocessed $data --output $full --check
& $py .\03_MobileNetV3_Full_FineTuning\scripts\FurniCheck_Comment7_FineTune.py --root $run --preprocessed $data --output $full --train
& $py .\03_MobileNetV3_Full_FineTuning\scripts\FurniCheck_Comment7_FineTune.py --root $run --preprocessed $data --output $full --evaluate
```

## DINOv2-Small

Use a fresh output directory and the corresponding original or reproduced full-student checkpoint folder for the benchmark. The script can download the official pretrained model if not cached.

```powershell
$small = "$out\dinov2_small"
& $py .\04_DINOv2_Small\scripts\FurniCheck_DINOv2_Small.py --root $run --preprocessed $data --output $small --check
& $py .\04_DINOv2_Small\scripts\FurniCheck_DINOv2_Small.py --root $run --preprocessed $data --output $small --train
& $py .\04_DINOv2_Small\scripts\FurniCheck_DINOv2_Small.py --root $run --preprocessed $data --output $small --evaluate
& $py .\04_DINOv2_Small\scripts\FurniCheck_DINOv2_Small.py --root $run --preprocessed $data --output $small --finetune-output $full --benchmark
```

## Additional-set evaluation

Use the documented 60-image collection, separate from the 1,500-image dataset. The evaluation script cannot independently establish photo provenance; retain actual source URLs and permissions. Run the duplicate precheck before inference. Do not change locked thresholds or models. The archived results concern M0–M4 and M5 only.

```powershell
$new = "D:\External_Test_Real"
& $py .\05_Additional_60_Image_Test\scripts\FurniCheck_External_Test.py --root $run --preprocessed $data --external $new --source-type real --device cuda --output "$out\verified_real" --check
& $py .\05_Additional_60_Image_Test\scripts\FurniCheck_External_Test.py --root $run --preprocessed $data --external $new --source-type real --device cuda --output "$out\verified_real"
```

Default expected count is 10 images per category-condition group; use the documented option for a different count. Do not tune thresholds using the new test.

## Reproduce updated figures (no model training needed)

```powershell
& $py .\06_Training_Loss_Figure\scripts\FurniCheck_Plot_Training_Loss.py --root . --output "$out\loss"
& $py .\07_Paper_Figures\scripts\FurniCheck_Plot_Confusion_Matrices.py --root . --output "$out\confusion"
```

These scripts read archived numeric results. Figure 4 shows M3/M4 (15 fold-seed runs) and M6/M7 (3 seeds); sample-SD bands are descriptive. Regenerate outside this immutable archive so the SHA-256 manifest remains valid.
