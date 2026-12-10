Conclusions: XGBoost

1. Structure: shallow trees win, as for HGB. Inner J ranks depth 3 (96.24), lossguide 7 leaves (96.22) and depth 4
   (96.22) at 500 trees on top; depth 8 / 31 leaves are worse and far more expensive; depth 2 needs > 500 trees.
   More trees help up to 500 at lr 0.2 (100 -> 250 -> 500: clean 97.69 -> 97.96 -> 97.98 for depth 4, confirmed).
2. Confirmed best XGB (depth 4, lr 0.2, 500 trees, mix0.5): clean 97.98 +- 0.06 (SVM 97.91, McNemar p 0.49-0.87),
   stress mean 95.19 (SVM 95.03), held-out 94.03 (SVM 93.52), p5 84.29 (SVM 86.80) -> WORSE vs the SVM on every
   seed, purely because of S5 noise 1.0 (XGB ~84 vs SVM ~87). It behaves like the HGB finalist (84.78) but runs in
   0.53 ms per row instead of 5 ms.
3. Sit/stand: XGB has the best stand recall of the singles (96.08 vs SVM 94.58) and lower sit precision; its errors
   are complementary to the SVM's, which is why it is a useful ensemble member.
4. X2 learning rate x trees: lr 0.05 needs 1,000 trees and lr 0.1 1,000 trees to match lr 0.2 / 500 (inner J
   96.18 / 96.22 vs 96.22); no robustness gain from smaller steps, at 2x the trees.
5. X3 sampling: column sampling is the only knob that helps, a little: colsample_bytree 0.3 / bynode 0.1 at 250 trees
   top the inner-J ranking at screening (96.27-96.28). Confirmed on 3 seeds they tie with the finalist (inner J 96.22
   vs 96.13; clean 97.97 / 97.89; p5 85.1, +0.8 vs the finalist but still -1.7 vs the SVM -> WORSE x3), and inside
   the SVM ensembles they give the same results (soft_platt_Jrob with cst0.3: ADOPT x3, 98.03 / p5 87.84).
6. X4 regularisation: min_child_weight, gamma, lambda, alpha all lower inner J (gamma 2 worst, 95.05); max_bin 32/64
   is neutral (a free memory/latency saving).
7. X5: dart (rate_drop 0.1 / 0.3) 95.95-95.96 inner J, below gbtree; gblinear 90.6-92.5 (clean 92-96, p5 60-79),
   a contrast only.
8. Net: no XGB variant changes any verdict. The finalist xgb_d4_n500 is kept; xgb_d4_cst0.3_n250 is an equivalent,
   cheaper (250 trees) alternative.
