# Classical / statistical unsupervised denoisers for a row-heteroscedastic noisy block (7,200 x 201 inside a 7,200 x 561 HAR matrix)

Setting assumed throughout: X = [C | Y], C = 360 clean columns, Y = S + N where S is the 7,200 x 201 latent signal block and N_ij ~ N(0, sigma_i^2) iid, with sigma_i in [0.15, 5.0] set by the class label. Per-column pooled SNR ~0.009. Test rows arrive one at a time; there are no labels at test time; the output must not encode sigma_i.

Notation for the random-matrix numbers below: n = 7,200 rows, p = 201 noisy columns, aspect ratio beta = p/n = 201/7200 = 0.0279. So sqrt(beta) = 0.167, beta^(1/4) = 0.409, the singular-value bulk edge is 1 + sqrt(beta) = 1.167, and the eigenvalue bulk edge is (1 + sqrt(beta))^2 = 1.362 in units of noise variance. I worked these out from the formulas cited below.

---

## Q1. PCA / truncated SVD, optimal singular-value shrinkage (Gavish & Donoho), and the BBP threshold: can low-rank structure be detected in a 7000 x 201 block at SNR ~0.01?

### Takeaway
Probably yes, if the signal is concentrated in a few directions. BBP and Gavish–Donoho detectability depend on each spike's strength (the signal variance along one direction, divided by the noise variance), not on per-column SNR. The total signal-to-noise budget of about 201 x 0.009 ≈ 1.8 is roughly 11 times the threshold sqrt(p/n) ≈ 0.167, so a signal of rank up to about 10 could clear it under homoscedastic noise. Row heteroscedasticity makes this worse at a fixed average noise level. Even when it succeeds, PCA leaves σ_i in the output, because the residual noise inside the retained subspace still scales with σ_i.

### Cited Findings
- BBP threshold: when p/n → α, a spike of strength θ (noise variance 1) is detectable only if θ > √α. Equivalently, the population eigenvalue must exceed 1 + √(p/n). Below the threshold, the top sample eigenvalue sticks to the Marchenko–Pastur edge and the sample eigenvector is asymptotically orthogonal to the true direction. Above it, the overlap stays bounded away from zero. This is due to Baik, Ben Arous & Péché (2005) for complex data and Baik & Silverstein (2006) for real data. — [Berthet & Rigollet, arXiv:1202.5070](https://arxiv.org/pdf/1202.5070); [arXiv:1311.5179 (Deshpande & Montanari, Sparse PCA via covariance thresholding)](https://arxiv.org/pdf/1311.5179)
- The threshold sits at the √(p/n) scale because ‖Σ̂ − Σ‖ = O_P(√(p/n)). — same sources as above (search-snippet level; not re-read in full).
- Gavish & Donoho (optimal hard threshold): with known noise level, the optimal hard threshold for a square matrix is (4/√3)·√n·σ ≈ 2.309·√n·σ. With unknown σ it is 2.858 × the median empirical singular value. The paper also gives a general λ*(β) for non-square matrices, which I did not extract. — [Gavish & Donoho, arXiv:1305.5870](https://arxiv.org/abs/1305.5870)
- Gavish & Donoho (optimal shrinkage, 2017 IEEE TIT): a signal singular value x can be recovered only when x ≥ β^{1/4}. Below that, the data singular value lands at the bulk edge 1 + √β and its singular vectors carry no usable signal. The Frobenius-optimal shrinker is η*(y) = (1/y)·√((y² − β − 1)² − 4β) for y ≥ 1 + √β, and 0 otherwise. Every data singular value inside the noise bulk is set to zero. — [Gavish & Donoho, "Optimal Shrinkage of Singular Values", arXiv:1405.7511](https://ar5iv.labs.arxiv.org/html/1405.7511)
- ScreeNOT (Donoho, Gavish & Romanov, Annals of Statistics 2023) gives an MSE-optimal hard threshold for singular values under correlated or general noise whose covariance is unknown and may not be separately estimable. It assumes the noise singular values have a compactly supported limiting distribution. Implementations: R `ScreeNOT::adaptiveHardThresholding` and a Python package on PyPI. — [arXiv:2009.12297](https://arxiv.org/abs/2009.12297v3); [CRAN ScreeNOT](https://stat.ethz.ch/CRAN/web/packages/ScreeNOT/refman/ScreeNOT.html)
- For a fixed average noise variance, PCA's asymptotic recovery on data whose noise varies by sample is always worse than on homoscedastic data. The average noise variance therefore gives an overly optimistic picture of PCA performance. — [Hong, Balzano & Fessler, "Asymptotic performance of PCA for high-dimensional heteroscedastic data", JMVA 2018, arXiv:1703.06610](https://arxiv.org/abs/1703.06610)

### Inferences
- Mapping to our numbers (Gavish–Donoho normalization Y/(σ√n), with x² equal to the spike strength θ): detection needs θ_k > √β ≈ 0.167, i.e. x_k > 0.409. If the per-column signal variance is 0.009·σ̄², the total signal energy across the 201 columns is about 1.8·σ̄². A rank-r signal with equal spikes has θ ≈ 1.8/r, so r up to about 10 clears the BBP threshold, and r = 1–3 clears it comfortably. If the signal is spread over many weak directions (r ≫ 10), PCA on Y alone finds nothing.
- The pooled SNR of 0.009 is probably dominated by the σ = 5 rows. Noise variance runs from 0.0225 to 25, a factor of about 1,100. The σ = 0.15 rows on their own may have per-column SNR far above 1. Unweighted PCA wastes them, and Hong et al. 2018 show unweighted PCA is penalized by heteroscedasticity. Whitening or weighting rows by σ_i should help a lot. I have not computed this because the class proportions and true signal variance are needed.
- Out-of-sample use is easy: fit V_k on training data, then for a test row compute ŷ = μ + V_k V_kᵀ(y − μ) (with shrinkage weights if wanted). No labels are needed.
- Leak: the projected residual V_kᵀn has covariance σ_i² I_k. Even with k = 3, the norm of the projected residual separates σ = 0.15 from σ = 5 (variance ratio ≈ 1,100). The PCA-denoised output therefore still carries σ_i unless the signal part dominates in every row, and for the σ = 5 rows it does not. Projection reduces the leak but does not remove it.
- The rank and spike strengths can be checked directly: compute the singular values of the centered Y, preferably after row-whitening, and compare them with the bulk edge (1 + √β)·σ√n, or run ScreeNOT. A cheaper check is to look at the eigenvalues of Cov(Y) − diag above (1 + √β)²σ².

### Gaps
- I did not extract the general Gavish–Donoho λ*(β) or the ω(β) coefficient for β ≈ 0.028. Read Table/Eq. in arXiv:1305.5870.
- The actual rank of S and the class mix of σ_i are not known to me, so the detectability claim is conditional.
- I did not verify whether ScreeNOT's assumptions (compactly supported noise singular-value limit) hold for a two-point or six-point mixture of row variances. They likely do, since the noise is a bounded-variance mixture, but this is unverified.

---

## Q2. Heteroscedastic PCA methods (HeteroPCA, HePPCAT, weighted PCA, ScreeNOT, row whitening): which model per-row noise variance?

### Takeaway
HePPCAT and optimally weighted PCA (Hong et al.) are the methods built for noise variance that differs by sample, which matches our case. HeteroPCA is built for heteroskedasticity across coordinates: it fixes the biased diagonal of the covariance. It would apply to our per-row case only through the n × n Gram matrix (transposed problem), and that formulation does not give a per-row test-time map. All of these estimate a subspace. None removes σ_i from the denoised output.

### Cited Findings
- HeteroPCA (Zhang, Cai & Wu, Annals of Statistics 50(1):53–80, 2022) iteratively imputes the diagonal of the sample covariance to remove bias caused by heteroskedasticity. It is provably optimal under a generalized spiked covariance model. Applications include SVD under heteroskedastic noise, Poisson PCA, and incomplete data. Classical PCA can be inconsistent under heteroskedastic noise. — [arXiv:1810.08316](https://arxiv.org/abs/1810.08316); [Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-50/issue-1/Heteroskedastic-PCA-Algorithm-optimality-and-applications/10.1214/21-AOS2074.short)
- HeteroPCA degrades as the signal's condition number grows. "Deflated HeteroPCA" (Chen & Zhou, Annals of Statistics 2025) addresses this. — [search summary pointing to par.nsf.gov records](https://par.nsf.gov/servlets/purl/10625609) (unverified: I did not open the paper)
- HePPCAT (Hong, Gilman, Balzano & Fessler, IEEE TSP 2021): "PCA treats all samples uniformly so degrades when the noise is heteroscedastic across samples." HePPCAT uses alternating maximization to estimate both the factors and the unknown noise variances. The noise model groups samples by noise level, with the variances unknown. — [arXiv:2101.03468](https://arxiv.org/abs/2101.03468); [published PDF](https://web.eecs.umich.edu/~fessler/papers/lists/files/jour/21/hong-21-hpp.pdf). Extensions: HeMPPCAT for mixtures ([arXiv:2301.08852](https://arxiv.org/abs/2301.08852v2)) and SHASTA-PCA for streaming with missing data ([arXiv:2310.06277](https://arxiv.org/pdf/2310.06277v1.pdf)).
- Optimally weighted PCA (Hong, Yang, Fessler & Balzano, SIAM J. Math. Data Sci. 5(1), 2023): uses the leading eigenvectors of a weighted sample covariance Σ w_i y_i y_iᵀ. In high dimensions the optimal weights converge to a simple function of the signal and noise variances, and they are not the inverse-noise-variance weights common in practice. The asymptotic weights are close to optimal at moderate size. — [arXiv:1810.12862](https://arxiv.org/abs/1810.12862v2); [SIMODS PDF](https://web.eecs.umich.edu/~fessler/papers/lists/files/jour/23/hong-23-owp.pdf)
- ScreeNOT handles correlated or unknown noise structure in the threshold choice (see Q1). — [arXiv:2009.12297](https://arxiv.org/abs/2009.12297v3)

### Inferences
- Per-row σ_i is easy to estimate without labels, at both train and test time. When signal is negligible relative to noise, σ̂_i² = ‖y_i − ŝ_i‖²/201 ~ σ_i² χ²_201/201, which has relative SD of about √(2/201) ≈ 10% in variance and 5% in σ (standard chi-square fact). That is enough to separate 0.15 from 5.0 perfectly. This is how HePPCAT, weighted PCA and row-whitening can be applied out-of-sample: estimate σ̂_i from the row, then weight or whiten. It also confirms that any per-row noise estimate is a label shortcut.
- Row whitening (y_i / σ̂_i) makes the noise homoscedastic, so the standard Gavish–Donoho or BBP machinery applies. It also rescales the signal row by row by 1/σ_i, so the rows with σ = 0.15 dominate the subspace estimate. That is good for subspace estimation. For the final output, though, you must un-whiten (multiply back by σ̂_i) or project the original y_i, and both routes reintroduce σ_i.
- Recommended use in our setting: use HePPCAT or weighted PCA only to estimate the subspace V_k (and possibly the per-class σ structure for diagnostics). Then decide separately what to output. See Q5 and Q6: the output that is safe from the leak is the one predicted from the clean columns.
- HeteroPCA's diagonal-deletion idea transfers cheaply even without its iterations. Under our model the noise covariance of Y is (avg σ²)·I, which is homoscedastic across columns, because each row's noise is iid across columns. The column covariance Cov(Y) = Cov(S) + σ̄² I is therefore unbiased apart from an isotropic shift. Column-wise HeteroPCA buys little. The per-row heteroscedasticity matters for efficiency (weighting), not for bias, in the p × p covariance.

### Gaps
- I did not extract the closed-form asymptotic optimal weights from Hong et al. 2023 (from memory they are roughly w_i ∝ 1/(σ_i²(θ + σ_i²)), but this is unverified).
- I did not confirm whether HePPCAT's public Julia code supports projecting a single new sample with unknown σ. Doing so by hand is a straightforward PPCA posterior.
- I did not verify that the published HeteroPCA paper covers the row-heteroscedastic (transposed) case explicitly. The abstract only names "SVD under heteroskedastic noise".

---

## Q3. Probabilistic PCA / factor analysis with per-sample noise, EM, and empirical Bayes matrix denoising (EBMF/flashier, EB-PCA)

### Takeaway
Standard FA and PPCA, including sklearn's, model noise per feature, not per sample. flashier (EBMF) is the only off-the-shelf tool found that directly estimates a per-row residual variance (`var_type = 1`) or a Kronecker row × column variance. EB-PCA (Zhong, Su & Fan) gives Bayes-optimal shrinkage of PCs under spiked models but assumes homoscedastic noise. All of these are posterior-mean shrinkers. With a per-row σ_i, the amount of shrinkage depends on σ_i, so the output leaks σ_i.

### Cited Findings
- sklearn `FactorAnalysis`: noise is "zero mean and has an arbitrary diagonal covariance matrix", with `noise_variance_` of shape (n_features,), i.e. one variance per feature. PCA is the isotropic special case. `transform()` returns the posterior mean of the latent variables for new samples, so the model works out of sample. — [sklearn FactorAnalysis docs](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.FactorAnalysis.html)
- EBMF (Wang & Stephens, JMLR 22, 2021) estimates priors on factors and loadings from the data, with fitting reduced to repeated empirical-Bayes normal-means problems through a variational approximation. It is implemented in R `flashier` (CRAN 1.0.7). — [JMLR](https://jmlr.csail.mit.edu/beta/papers/v22/20-589.html); [arXiv:1802.06931](https://arxiv.org/pdf/1802.06931v3.pdf)
- flashier `var_type` options: `0` = one constant residual variance; `1` = one variance per row; `2` = one per column; `c(1,2)` = rank-one (Kronecker) structure s_ij = a_i b_j, which is "typically much slower". `S` accepts known standard errors as a scalar, a row or column vector, or a matrix. The reference manual documents no projection method for new rows. — [flashier reference manual](https://cran.ms.unimelb.edu.au/web/packages/flashier/refman/flashier.html)
- EB-PCA (Zhong, Su & Fan, JRSS-B 84(3):853–878, 2022) combines the Kiefer–Wolfowitz NPMLE prior, random-matrix-theory distributions of sample PCs, and AMP refinement. It reaches Bayes-optimal accuracy in spiked models (it matches oracle Bayes AMP) and gives the largest gains when the prior has strong structure. — [arXiv:2012.11676](https://arxiv.org/abs/2012.11676v3)
- HePPCAT is the PPCA-with-per-group-noise version, fitted by alternating maximization (see Q2). — [arXiv:2101.03468](https://arxiv.org/abs/2101.03468)

### Inferences
- A per-sample-noise PPCA posterior is easy to write: for row i with loadings W (p × k) and noise σ_i², E[z_i | y_i] = (WᵀW + σ_i² I)⁻¹Wᵀ(y_i − μ) and ŝ_i = W E[z_i | y_i]. This is the standard PPCA posterior with σ² replaced by σ_i². It can be applied out of sample once σ̂_i is estimated from the row. The shrinkage factor tends to 1 for σ = 0.15 rows and to about 0 for σ = 5 rows, so ‖ŝ_i‖ itself encodes σ_i, and therefore the label. This is a leak by construction.
- flashier with `var_type = 1` would fit training data well but needs a custom out-of-sample step: fix the factors (`flash_factors_fix`) and solve for a single row's loadings. It is also R-only. It is not worth adopting over a hand-written PPCA posterior unless sparse or nonnegative priors matter.
- EB-PCA's homoscedastic assumption is violated. It could be applied after row-whitening, but then un-whitening reintroduces σ_i (see Q2).

### Gaps
- I did not find a maintained Python EM implementation of "PPCA with per-sample noise variance" (other than HePPCAT in Julia). EBMF Python ports exist, I believe, but I have not verified them.
- I did not verify EB-PCA's software availability or its out-of-sample capability.

---

## Q4. Conditional-mean regression from the clean columns (treated as unsupervised), the Noise2Noise relation, and matrix completion (softImpute / iterative SVD)

### Takeaway
Regressing Y on C with squared loss converges to E[S | C], because the noise is zero-mean and independent of C. This is exactly the Noise2Noise argument. It needs no labels, applies per row at test time, and its output is a function of C only, so it cannot carry σ_i. Matrix completion with Y treated as missing at test time is the low-rank, unsupervised cousin of the same idea. Heavy noise in the targets only costs estimation variance, which falls as 1/n.

### Cited Findings
- Noise2Noise (Lehtinen et al., ICML 2018): under L2 loss the minimizer is the mean of the targets, so targets can be corrupted with zero-mean noise without changing the learned function. The extra error from noisy targets equals the average target-noise variance divided by the number of training samples. No likelihood model of the noise and no prior on clean data are needed. L1 gives the median instead. — [arXiv:1803.04189](https://arxiv.org/pdf/1803.04189); [PMLR](https://proceedings.mlr.press/v80/lehtinen18a.html)
- Gaussian conditioning: for jointly Gaussian (x₁, x₂), E[x₁ | x₂ = a] = μ₁ + Σ₁₂Σ₂₂⁻¹(a − μ₂), with conditional covariance equal to the Schur complement Σ₁₁ − Σ₁₂Σ₂₂⁻¹Σ₂₁. — [Wikipedia: Multivariate normal distribution](https://en.wikipedia.org/wiki/Multivariate_normal_distribution)
- softImpute (Mazumder, Hastie & Tibshirani, JMLR 11:2287–2322, 2010) fills missing entries by iterative soft-thresholded SVD (nuclear-norm regularization) with warm starts along a regularization path. softImpute-ALS (Hastie et al., JMLR 16, 2015) is a faster alternating-least-squares variant. The R package `softImpute` is on CRAN. — [JMLR 2010](https://www.jmlr.org/papers/v11/mazumder10a.html); [JMLR 2015](https://www.jmlr.org/papers/v16/hastie15a.html); [CRAN](https://cran.r-project.org/web/packages/softImpute/refman/softImpute.html)

### Inferences
- With Y = S + N, E[N | C] = 0 and N ⟂ C, we get E[Y | C] = E[S | C]. So any consistent regressor of Y on C (ridge, PLS, reduced-rank regression, kNN, GBM) fit on noisy targets estimates E[S | C] without bias. This is Noise2Noise with C as the "other noisy view".
- Effective sample size: target-noise variance differs by row (0.0225 to 25), so ordinary least squares is unbiased but inefficient. Weighted least squares with weights 1/σ̂_i² is BLUE for the coefficients. The weights only affect training. The test-time map ŝ = f(C) still has no σ input, so it stays leak-free. The training-time weights correlate with the label, but that only changes which rows inform the fit, not what the output can encode.
- Caution: the weighting skews the fit toward the σ = 0.15 classes. If E[S | C] differs by class (a nonlinear relationship), the fit will be best for low-noise classes. Unweighted or class-balanced fitting avoids this at a cost in variance.
- With 7,200 rows, 360 predictors and 201 targets, full OLS has a parameter-to-sample ratio of about 0.05 per target, so some variance inflation is expected. Reduced-rank regression or ridge, with the rank chosen by the BBP analysis of Q1, is the natural fix. Reduced-rank regression of Y on C with rank k is the supervised-by-C analogue of PCA denoising.
- Matrix-completion view: stack [C | Y] for training rows. At test time, mark the test row's Y as missing and impute it from its C with softImpute, iterative SVD, or sklearn `IterativeImputer`. The result is a low-rank estimate of E[Y | C], also leak-free. The test row's own noisy Y is never read. If you instead keep Y as observed (true denoising), the output depends on y_i again and so on σ_i.
- Test for whether the noisy block adds anything: compare cross-validated predictive R² of Y from C with the fraction of Y-variance that is signal (≈ 0.009/(1 + 0.009) ≈ 0.9% pooled). If R²(Y | C) is already close to that ceiling, C explains essentially all of S, and Y is redundant.

### Gaps
- I found no peer-reviewed paper that applies exactly this "regress noisy block on clean block as unsupervised denoising" in tabular ML. The closest are Noise2Noise and the imputation literature. The equivalence argument above is mine, though it is elementary.
- I did not check sklearn `IterativeImputer` docs this session, so I cite no specifics for it.

---

## Q5. Wiener filtering / James–Stein / per-row shrinkage when sigma_i is estimable

### Takeaway
Per-row Wiener or James–Stein shrinkage is MSE-optimal when σ_i is known or estimated: ŝ_i = m_i + K_i(y_i − m_i) with K_i = Σ_e(Σ_e + σ_i²I)⁻¹, where m_i is a prior mean such as E[S | C]. But K_i is an explicit function of σ_i. Its output either equals m_i (σ large) or approximately y_i (σ small), and these two regimes are statistically distinguishable. That is precisely the leak to avoid.

### Cited Findings
- Gaussian conditional mean and Schur-complement covariance (the Wiener/Kalman form) — [Wikipedia: Multivariate normal distribution](https://en.wikipedia.org/wiki/Multivariate_normal_distribution)
- Bayes-optimal PCA shrinkage (EB-PCA) and EBMF are empirical-Bayes versions of this, with priors learned from data — [arXiv:2012.11676](https://arxiv.org/abs/2012.11676v3); [JMLR EBMF](https://jmlr.csail.mit.edu/beta/papers/v22/20-589.html)
- Singular-value shrinkage η*(y) zeroes everything inside the noise bulk — [arXiv:1405.7511](https://ar5iv.labs.arxiv.org/html/1405.7511)

### Inferences
- Derivation (my own, from the Gaussian conditioning formula): model S = BC + E with residual E ~ N(0, Σ_e) independent of C, and Y = S + N with N ~ N(0, σ_i² I). Then E[S | C, Y] = BC + Σ_e(Σ_e + σ_i² I)⁻¹(Y − BC). The noisy block contributes only through the residual Y − BC, weighted by the gain K_i.
  - When tr(Σ_e) ≪ p·σ_i² (C predicts S well, or the row is noisy), K_i ≈ 0 and the optimum is E[S | C].
  - For σ = 0.15 rows, K_i can be large, and Y genuinely adds information about S beyond C.
- The leak is unavoidable for any σ-adaptive shrinker. The output's residual component K_i(Y − BC) has covariance K_i(Σ_e + σ_i²I)K_iᵀ, which is σ-dependent. A classifier on the denoised output could therefore recover σ_i, and with it the label.
- Leak-free alternatives (inferences, not from literature):
  1. Output E[S | C] only (K = 0). This is fully leak-free, but discards any extra information Y holds for low-noise rows.
  2. Noise equalization ("re-noising"): add independent N(0, (σ_max² − σ̂_i²)I) to each row so that every row has σ = σ_max = 5, then apply a single fixed K. The output distribution no longer depends on σ_i, up to error in σ̂_i. But the information left is only what a σ = 5 row contains, where per-column SNR is tiny, so in practice this collapses to about E[S | C].
  3. Use a fixed gain K (not σ-adaptive). This reduces but does not remove the leak, because the K·N term still scales with σ_i.
- James–Stein's positive-part shrinkage toward m_i has a data-driven factor (1 − (p − 2)σ_i²/‖y_i − m_i‖²)₊ that depends on σ_i, so it has the same leak. I have not fetched a source this session; this is the textbook form.

### Gaps
- I fetched no source on James–Stein / Efron–Morris this session. The formula above is from memory and should be verified (e.g. Efron & Morris 1973, JASA).
- The prompt's "duplicate columns" idea (estimating σ_i from pairs of columns sharing signal) is plausible. Differences of duplicate columns cancel signal and give a pure noise estimate with variance 2σ_i². I have not verified that such duplicates exist in the 201-column block.

---

## Q6. Theory: when noise is independent of a well-predicted signal, is E[S | C] the best you can do, so the block adds nothing beyond C?

### Takeaway
Not exactly. Y adds information beyond C whenever the residual S − E[S | C] is non-negligible relative to σ_i². That is when the low-noise rows help. The data-processing inequality says that any denoised output f(C, Y) cannot carry more information about the label than (C, Y) jointly. It also implies that an output depending only on C cannot carry the σ shortcut (which lives in N), as long as σ ⟂ C given the label. Practically, E[S | C] is the leak-free optimum: it is the best estimate among all estimators that do not read Y.

### Cited Findings
- Gaussian conditioning: E[S | C, Y] differs from E[S | C] by the gain term in Q5. The conditional covariance (Schur complement) shrinks when Y is added only to the extent the residual variance is comparable to the noise. — [Wikipedia: Multivariate normal distribution](https://en.wikipedia.org/wiki/Multivariate_normal_distribution)
- Noise2Noise: the L2 minimizer under zero-mean target noise equals the clean conditional mean. — [arXiv:1803.04189](https://arxiv.org/pdf/1803.04189)
- Heteroscedastic noise makes recovery strictly worse than homoscedastic noise at the same average variance. — [arXiv:1703.06610](https://arxiv.org/abs/1703.06610)

### Inferences
- Formal statement (mine): let L = label, σ = g(L), N | σ ~ N(0, σ²I), N ⟂ (S, C) given L. For any test-time map f, I(f(C, Y); L) ≤ I(C, Y; L) (data-processing inequality). If f depends on C only, then f(C) ⟂ N given C, so the σ-specific information I(Y; L | C), which flows partly through ‖Y − E[S | C]‖, is entirely excluded. If f reads Y, it can only avoid carrying σ if it is invariant to the scale of Y − E[S | C]. That is impossible for a nontrivial denoiser, because the statistic ‖y_i − m_i‖²/p ≈ tr(Σ_e)/p + σ_i² is a near-sufficient statistic for σ_i.
- Leak-free information ceiling: under the constraint that the output is a measurable function of C alone, E[S | C] is MSE-optimal (L2 projection). If the hidden test device lacks the noise, E[S | C] is still well-defined there, since it never touched N. Under the same constraint, the noisy block's role reduces to providing training targets for learning the map C → S.
- How much is lost by not reading Y: in the Gaussian model, the MSE gap between E[S | C] and E[S | C, Y] for row i is tr(Σ_e) − tr(Σ_e − Σ_e(Σ_e + σ_i²I)⁻¹Σ_e) = tr(Σ_e(Σ_e + σ_i²I)⁻¹Σ_e). This is small when σ_i² ≫ ‖Σ_e‖, i.e. for noisy rows, and potentially large for σ = 0.15 rows if C predicts S poorly. Estimate Σ_e empirically: Cov(Y − f̂(C)) − diag(mean σ̂²) on held-out data. If it is about 0, Y carries nothing beyond C, and the block can be replaced by f̂(C) or dropped.
- Practical consequence: given the "no σ in the output" constraint, the leading recommendation from the classical literature is: (1) learn f(C) ≈ E[Y | C] = E[S | C] with (weighted) ridge or reduced-rank regression on noisy targets; (2) choose the rank with a BBP / Gavish–Donoho / ScreeNOT analysis of the whitened residual matrix; (3) either replace Y by f(C) or drop Y. A simpler leak-free alternative to (1)–(3) is to train the classifier on C only. Replacing Y by f(C) only adds value if the downstream model benefits from the reparameterization, because f(C) is a deterministic function of C. Information-theoretically it adds nothing to C for a flexible classifier.

### Gaps
- I found no paper stating this "leak-free = σ-invariant = must not read Y" impossibility formally. It is my own argument and should be checked or simulated (e.g. train a classifier to predict the label from the denoised Y alone, for each method).
- Whether the hidden test device has noise of a different form (none, homoscedastic, or a different σ map) is unknown. This determines whether reading Y at all is safe.
