# Upload to your existing FurniCheck GitHub repository

1. Extract the ZIP into D:\ (or another local directory). Keep this folder intact; do not upload the ZIP itself if you want browsable files.
2. Run python verify_bundle.py from the extracted folder. No model training or inference occurs.
3. Copy this entire folder into the root of your local FurniCheck repository. In the repo root, run:
```powershell
git status
git add -- FurniCheck_Revision_Experiments_GitHub
git diff --cached --stat
git commit -m "Add verified FurniCheck revision experiments and reproducibility evidence"
git push
```
Only the staged supplement is included if no unrelated changes were already staged. Review git status before committing. This is not a replacement for the original run. Do not force-push. Do not add raw photo archives or credentials. Review pre-existing public image archives separately before submitting the paper.
