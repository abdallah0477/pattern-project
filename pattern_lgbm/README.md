# Pattern-repo final model (cols 266-560 -> LightGBM)

Copied from /home/elhussienawad/Pattern on 2026-12-12 (commit d9e38f0).

- `har_lgbm.pkl`: fitted sklearn Pipeline `ColumnSlice(266, 561)` -> `LGBMClassifier`,
  trained on pooled train_data_a + train_data_b (7,209 rows). Input: raw 561 features. Output: label 0-5.
- `har/model.py`: needed to unpickle (defines `har.model.ColumnSlice`).

Reported: 5-fold CV 0.987, dev-eval 0.997 accuracy.

```python
import sys, joblib
sys.path.insert(0, "/home/elhussienawad/HAR/pattern_lgbm")
model = joblib.load("/home/elhussienawad/HAR/pattern_lgbm/har_lgbm.pkl")
model.predict(X)  # X: (n, 561)
```
