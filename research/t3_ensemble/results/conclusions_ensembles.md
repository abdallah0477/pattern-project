Conclusions: ensembles around the RBF-SVM (confirmed numbers: 3 outer seeds x 10 stress seeds)

1. SVM + HGB is the core pair. Every reasonable combiner (Platt soft vote, LR-calibrated soft vote, gate, stacking)
   gives +0.2-0.3 clean (McNemar p < 0.05 on most seeds), +0.6-0.9 stress mean, +0.8-1.1 held-out noise, but only
   +0.2-0.5 p5 -> EQUIV under the pre-registered rule. Best: stack_lr[SVM+HGB(+LR or +XGB)] 98.17-98.20 clean,
   stress mean 95.9, held-out 94.7-94.8.
2. The weight sweep shows why the soft vote works: Platt-calibrated SVM probabilities are much sharper than HGB's,
   so the inner optimum sits at SVM weight 0.40-0.50; above 0.5 the ensemble collapses to the SVM.
3. Only adding a noise-specialist SVM (trained with noise 1.0) and choosing the weights on the robustness-weighted
   inner objective Jrob pushes p5 over +1: soft_platt_Jrob[SVM+XGB+SVMnoise1.0] 97.98 / 95.55 / 87.94 / 94.28 and
   soft_platt_Jrob[SVM+HGB+XGB+SVMnoise1.0] 98.03 / 95.59 / 87.90 / 94.30 -> ADOPT on 3/3 seeds. The same family
   chosen on plain J keeps the clean gain instead (p5 +0.4). Margin over the threshold is small (+0.1 pt) and the
   family was chosen after screening, so the gain is real but small.
4. Nulls: LR members, two-SVM diversity (the inner CV gives all weight to SVM_REF), bagged SVMs, rank averaging,
   hard voting, margin gating, calibration / stacking on clean OOF only (robustness drops: p5 85.5 vs 87.2).
5. Inner J is a sensible but imperfect selector: it ranks stacks highest (they win on clean / held-out), but it
   does not favour the p5-oriented ensembles; with ~300 screened configurations, outer "best" numbers are optimistic.

Update: substituting the confirmed X3 colsample XGBs for xgb_d4_n500 reproduces the same ensemble results (ADOPT x3
for soft_platt_Jrob[SVM+XGB(cst0.3)+SVMnoise1.0]; stack_lr[SVM+XGB(cst0.3)] 98.18, EQUIV). Five-member stacking with
two extra SVM bandwidths (gamma 2^-7, 2^-9) is the most accurate on clean data (98.23, significant on 3/3 seeds) but
still EQUIV* under the rule; the extra SVMs are WORSE alone (97.69 / 97.72) yet useful as stacking inputs.
