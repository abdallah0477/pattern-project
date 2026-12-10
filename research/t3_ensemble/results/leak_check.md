# Leakage self-check

1. Structural asserts passed: 100 inner splits (2 directions x 10 seeds x 5 folds); augmentation-content checks on seeds 0-1. No original-row id or row content crosses any split; no test-device row in any training set.

2. Shuffled training labels (chance = largest class share of the evaluated set: A->B 19.5%, B->A 19.3%)

| direction | model | outer test-device acc | inner OOF acc |
|---|---|---|---|
| A->B | svm | 15.23 | 16.01 |
| A->B | hgb | 17.39 | 18.34 |
| B->A | svm | 16.56 | 16.84 |
| B->A | hgb | 15.79 | 16.98 |

3. Why the split must be over original rows (SVM_REF, A->B training device):

- naive 5-fold over augmented rows (copies of a row on both sides): **98.95%**
- 5-fold over original rows, augment inner-train only (ours): **97.86%**
- (for scale: the true cross-device clean accuracy of this SVM is about 97.9%.)

Total 1559s
