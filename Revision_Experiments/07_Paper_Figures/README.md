# Publication-safe figure assets

Figures 2–5 are the exact PNG files embedded in the latest standalone FurniCheck manuscript. Vector PDFs for Figures 2–4 are also provided. Figure 5 is supplied as the exact manuscript PNG; both benchmark CSVs needed for replotting are in 01_CPU_Benchmark and 04_DINOv2_Small. The latest Figure 4 and its plotting data are also located in 06_Training_Loss_Figure.

Figure 3 can be regenerated directly from saved 222-image prediction tables:
```powershell
python .\07_Paper_Figures\scripts\FurniCheck_Plot_Confusion_Matrices.py --root . --output .\regenerated\confusion
```

Figures 1, 6, 7 and 8 contain photographs or screenshots with unverified redistribution rights and are intentionally excluded. Standalone saliency maps (without photos/overlays) and the full eight-chair-error numeric analysis are available in 02_GradCAM_and_Error_Analysis. The full Word manuscript is intentionally not bundled for public upload. Caption text is the existing manuscript caption, not a new formatted conference-paper draft.
