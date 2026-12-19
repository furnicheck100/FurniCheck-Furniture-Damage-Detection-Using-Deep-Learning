# Historical notebook evidence

These small CSV tables are transcribed programmatically from the *displayed HTML outputs* of the original saved training notebook, not from a new run or the disk-level raw CSVs. Values may reflect notebook display rounding. They supplement, not replace, the original locked run a7f0b042185200cc9ee9255d in the main repository. No notebook photo outputs are copied.

Notebook source SHA-256: 83b5ce86ffe135d6db9dcbc2b428c4458cbef5e5142635de53314f5c6fdb7b2b

Output coordinates (zero-based cell, output):
- fusion_fold_summary.csv — cell 32, output 0
- adaptive_fusion_fold_seed_metrics.csv — cell 32, output 1
- static_fusion_fold_seed_metrics.csv — cell 32, output 2
- fusion_paired_pooled_oof.csv — cell 32, output 3
- frozen_student_development_fold_summary.csv — cell 40, output 0
- frozen_student_development_pooled_oof.csv — cell 40, output 4
- deployment_referral_comparison.csv — cell 68, output 9
- test_multiseed_paired.csv — cell 68, output 11

The original mean development fold AUROCs M1=0.9876 and M2=0.9867 differ by -0.0009; the paired pooled OOF M2–M1 difference is -0.0021. The original paired student development OOF estimate and its interval are kept as displayed and are distinct from the difference of development fold means, rounded to +0.0030 in the paper. The historical GPU timing summaries report medians without repeated-session spread. CPU conclusions should use the new repeated benchmark CSVs, not the older single benchmark.
