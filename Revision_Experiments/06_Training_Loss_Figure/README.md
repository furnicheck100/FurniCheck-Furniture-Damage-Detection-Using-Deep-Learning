# Learning curves (Figure 4)

The original student_loss_history.csv is retained unchanged. The latest figure contains four panels: M3/M4 frozen students (15 seed-fold runs per model) and M6/M7 full fine-tuning (3 seed runs per model). M3 common epochs 1–13; M4 common epochs 1–15; M6 common epochs 1–7; M7 common epochs 1–13. M4 uses T=1 and alpha=0.3. Frozen panels show hard-label training and validation BCE. Full fine-tuning panels show validation BCE only, since the logged training objectives are not equivalent to hard-label BCE. Bands indicate one sample standard deviation, not a confidence interval. The validation protocols differ, so compare curves within each matched pair rather than across protocols.

From the bundle root, run:
```powershell
python .\06_Training_Loss_Figure\scripts\FurniCheck_Plot_Training_Loss.py --root . --output .\regenerated\loss
```

The archived PNG/PDF and aggregated CSV are the latest Matplotlib figure artifacts; earlier two-panel plotting outputs are superseded. No retraining is required to regenerate the plot.
