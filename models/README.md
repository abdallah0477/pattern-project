# Model

`model.pkl` is the submitted model **C_ens**: an equal-weight soft vote of an RBF-SVM and XGBoost (500 rounds,
depth 4, trees stored as NumPy arrays) on robust per-row preprocessing (outlier flag, window standardization, KNN
imputation), trained on all 7,209 labelled rows of devices A + B plus augmentation (seed 2468). See the main
`readme.md` for the pipeline and expected performance.

It is not tracked in git (43 MB). Rebuild with `python tools/export_robust.py`, which also verifies the exported
model against the research code.
