# T3 steps 1-2 summary: finalists vs the T2 baseline (R0)

Every row is compared with R0 directly (not with the previous stage), with the same pre-registered rule.

| candidate | clean A->B | clean B->A | clean avg | McNemar vs ref (b/c) | stress mean | stress p5 | stress worst | sit/stand recall | latency µs (1 thr) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| R0 T2 baseline (300 trees, auto ES) | 97.81 | 98.03 | 97.92 | — | 93.61 | 75.51 | 73.59 | 95.2/96.2 | 4758 | reference |
| [1] (a) no ES @100 | 97.64 | 98.03 | 97.84 | 27/33, p=0.519 | 93.35 | 75.05 | 73.45 | 94.7/96.1 | 2922 | EQUIV |
| [2a] lr=0.2 @50 | 97.67 | 98.06 | 97.86 | 34/38, p=0.724 | 93.35 | 75.10 | 72.90 | 94.8/96.3 | 1531 | EQUIV |
| [2b] leaves=7, depth=4 @200 | 97.89 | 98.25 | 98.07 | 49/38, p=0.284 | 94.06 | 76.99 | 75.70 | 95.1/96.2 | 5845 | ADOPT |
| [2c] min_leaf=100, l2=0.0 @100 | 97.78 | 98.03 | 97.91 | 42/43, p=1.000 | 93.78 | 76.49 | 75.34 | 94.6/95.8 | 2934 | EQUIV |
| [2d] max_features=0.3 @250 | 97.78 | 97.97 | 97.88 | 40/43, p=0.826 | 94.25 | 78.13 | 76.53 | 95.2/95.5 | 7068 | ADOPT |
| [2d] max_features=0.3 @75 | 97.59 | 97.70 | 97.64 | 39/59, p=0.054 | 93.66 | 77.20 | 75.53 | 94.7/95.0 | 2197 | ADOPT |
| [2d] max_bins=128 @75 | 97.48 | 98.00 | 97.74 | 36/49, p=0.193 | 93.62 | 76.68 | 74.73 | 94.4/95.5 | 2203 | ADOPT |
| [2d] max_bins=64 @100 | 97.89 | 97.81 | 97.85 | 39/44, p=0.661 | 93.72 | 76.83 | 74.98 | 94.5/95.6 | 2826 | ADOPT |

Candidates evaluated in stages 1-2d: 356. ADOPT vs R0: 59; EQUIV: 211.

Stage winners (chain): [1] (a) no ES @100 -> [2a] lr=0.2 @50 -> [2b] leaves=7, depth=4 @200 -> [2c] min_leaf=100, l2=0.0 @100 -> [2d] max_features=0.3 @250

Parameters of the shown rows:

- [1] (a) no ES @100: `{'learning_rate': 0.1, 'max_iter': 100}`
- [2a] lr=0.2 @50: `{'learning_rate': 0.2, 'max_iter': 50}`
- [2b] leaves=7, depth=4 @200: `{'learning_rate': 0.2, 'max_leaf_nodes': 7, 'max_depth': 4, 'max_iter': 200}`
- [2c] min_leaf=100, l2=0.0 @100: `{'learning_rate': 0.2, 'max_leaf_nodes': 7, 'max_depth': 4, 'min_samples_leaf': 100, 'l2_regularization': 0.0, 'max_iter': 100}`
- [2d] max_features=0.3 @250: `{'learning_rate': 0.2, 'max_leaf_nodes': 7, 'max_depth': 4, 'min_samples_leaf': 100, 'l2_regularization': 0.0, 'max_features': 0.3, 'max_iter': 250}`
- [2d] max_features=0.3 @75: `{'learning_rate': 0.2, 'max_leaf_nodes': 7, 'max_depth': 4, 'min_samples_leaf': 100, 'l2_regularization': 0.0, 'max_features': 0.3, 'max_iter': 75}`
- [2d] max_bins=128 @75: `{'learning_rate': 0.2, 'max_leaf_nodes': 7, 'max_depth': 4, 'min_samples_leaf': 100, 'l2_regularization': 0.0, 'max_bins': 128, 'max_iter': 75}`
- [2d] max_bins=64 @100: `{'learning_rate': 0.2, 'max_leaf_nodes': 7, 'max_depth': 4, 'min_samples_leaf': 100, 'l2_regularization': 0.0, 'max_bins': 64, 'max_iter': 100}`
