# Self-supervised / unsupervised neural denoising for the noisy tabular block (cols 65–265), and noise-level (label) leakage

Setting recap (from the assignment, not verified against data here): X is 7,200×561. Columns 65–265 have x = s + σ_row·ε, ε ~ N(0,1) iid per cell, σ_row ∈ [0.15, 5.0] fixed by the class label; per-column SNR ≈ 0.009. Columns 200–212 duplicate 213–225 in the clean signal with independent noise. The other 360 columns are clean. Rows arrive one at a time at test time, with no labels. σ_row predicts the label at about 98%, and that is a shortcut we must not pass through.

Notation used below: C = clean columns (360), N = noisy block (201 columns), s_j = clean value of noisy column j, σ = row noise std.

---

## Q1. Which self-supervised denoisers apply to tabular columns with independent per-cell noise and no clean targets?

### Takeaway
Methods whose guarantees rest only on zero-mean noise that is independent across coordinates (Noise2Noise, Noise2Self/J-invariance, Noise2Void-style masking) carry over to tabular columns, since none of their proofs needs spatial structure. Methods that assume a known, homoscedastic Gaussian noise level (SURE, R2R, Noisier2Noise) also apply, but only if σ is estimated per row. That estimation step is itself the shortcut. A classic denoising autoencoder (DAE) or a masked tabular pretext model (VIME/SCARF/ReMasker) uses the noisy values as targets. It becomes a valid denoiser only when the masking is J-invariant, so it is effectively Noise2Self.

### Cited Findings
- **Noise2Noise (Lehtinen et al., ICML 2018).** The L2-optimal parameters "remain unchanged, if input-conditioned target distributions p(y|x) are replaced with arbitrary distributions that have the same conditional expected values". So targets can be corrupted "with zero-mean noise". The paper notes that "none of the above relies on a likelihood model of the corruption, nor a density model (prior)". The requirement is 𝔼{ŷᵢ|x̂ᵢ}=yᵢ. In Appendix A.3 the corruptions are assumed "mutually uncorrelated" for the variance result. With finite data, "the variance is the average variance of the corruptions in the targets, divided by the number of training samples." — [Lehtinen et al. 2018, ar5iv §2](https://ar5iv.labs.arxiv.org/html/1803.04189)
- **Noise2Self (Batson & Royer, ICML 2019).** The method assumes noise is statistically independent across measurement dimensions while the true signal is correlated. It needs no clean data, prior, or noise estimate, and it is demonstrated on single-cell gene expression, which is non-image tabular-like data (Poisson capture model, Paul et al. dataset). — [Batson & Royer 2019, arXiv abstract](https://arxiv.org/abs/1901.11365); [ar5iv §6](https://ar5iv.labs.arxiv.org/html/1901.11365)
- **Noise2Void (Krull et al., CVPR 2019).** It assumes "the signal is not pixel-wise independent" and "the noise is conditionally pixel-wise independent given the signal". It is a blind-spot (masked-input) network, and later work (N2V2) reports checkerboard artifacts from blind-spot training. — [Krull et al. 2019, arXiv 1811.10980](https://ar5iv.labs.arxiv.org/html/1811.10980); summary via search of [CVF paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Krull_Noise2Void_-_Learning_Denoising_From_Single_Noisy_Images_CVPR_2019_paper.pdf) (I did not fetch the full text; the N2V2 artifact claim comes from a search snippet and is **unverified**)
- **Recorrupted-to-Recorrupted (Pang et al., CVPR 2021).** It builds noisy/noisy pairs from single noisy images by re-corruption, and "the cost function defined on the noisy/noisy image pairs is statistically equivalent to its supervised counterpart". The re-corruption needs the noise model and level to be known. A 2024 follow-up generalizes R2R beyond Gaussian noise. — [Pang et al. 2021, CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Pang_Recorrupted-to-Recorrupted_Unsupervised_Deep_Learning_for_Image_Denoising_CVPR_2021_paper.html); [Generalized R2R, arXiv 2412.04648](https://arxiv.org/pdf/2412.04648)
- **Noisier2Noise (Moran et al., CVPR 2020).** It forms Z = Y + M (extra synthetic noise from a known model), trains Z→Y with L2, then extrapolates "a second step" to estimate the clean signal. — [Moran et al. 2020, CVF](https://openaccess.thecvf.com/content_CVPR_2020/html/Moran_Noisier2Noise_Learning_to_Denoise_From_Unpaired_Noisy_Data_CVPR_2020_paper.html)
- **SURE-based training (Soltanayev & Chun, NeurIPS 2018).** It trains deep denoisers "only with noisy images" via Stein's Unbiased Risk Estimator for AWGN and reaches performance "close to" MSE-with-ground-truth training. SURE needs the Gaussian noise variance as an input. — [Soltanayev & Chun 2018, NeurIPS](https://papers.neurips.cc/paper_files/paper/2018/hash/c0560792e4a3c79e62f76cbf9fb277dd-Abstract.html); [arXiv 1803.01314](https://ar5iv.labs.arxiv.org/html/1803.01314)
- **Denoising autoencoders (Vincent et al., JMLR 2010).** These are autoencoders "trained locally to denoise corrupted versions of their inputs". The denoising criterion is "a tractable unsupervised objective to guide the learning of useful higher level representations". The original use is representation learning, where reconstruction targets are the uncorrupted inputs. — [Vincent et al. 2010, JMLR](https://www.jmlr.org/papers/v11/vincent10a.html)
- **VIME (Yoon et al., NeurIPS 2020).** It corrupts by masking features and replacing them with draws from each feature's empirical marginal. Pretext heads estimate the mask (BCE) and reconstruct the original values. — [VIME NeurIPS 2020 paper](https://proceedings.neurips.cc//paper/2020/file/7d97667a3e056acab9aaf653807b4a03-Paper.pdf); corruption and loss details as described in [arXiv 2209.01217](https://arxiv.org/pdf/2209.01217) (secondary source)
- **SCARF (ICLR 2022).** It is contrastive. A view is made by "selecting a random subset of its features and replacing them by random draws from the features' respective empirical marginal distributions". The output is a representation, not a reconstruction. — [Google Research page](https://research.google/pubs/scarf-self-supervised-contrastive-learning-using-random-feature-corruption/); [arXiv 2106.15147](https://arxiv.org/abs/2106.15147v1)
- **ReMasker (ICLR 2024).** It is a masked autoencoder for tabular imputation that "re-masks" another set of observed values and reconstructs them. It performs on par with or better than 13 methods on 12 benchmarks, and the paper's analysis suggests it learns "missingness-invariant representations". — [ICLR 2024 poster page](https://iclr.cc/virtual/2024/poster/18911)
- **TabNet self-supervised pretraining.** Not researched in this pass; see Gaps.

### Inferences
- **Applicability table** (my synthesis of the assumptions above; not taken from any one source):
  | Method | Needs | Fits our data? |
  |---|---|---|
  | Noise2Noise | two independent noisy copies of the same signal | Only for 200–212 ↔ 213–225 (13 pairs). Train f(x_{200..212}, context) → x_{213..225}; by Lehtinen §2 the optimum is E[s | inputs]. |
  | Noise2Self / J-invariant regression | noise independent across a partition J / J^c, zero-mean | Yes. Predict each noisy column (or the whole block) from C only, or from C plus noisy columns in a disjoint group. |
  | Noise2Void / masked AE (VIME, ReMasker) | same as Noise2Self, realized by masking the target cell from the input | Yes, if the loss is computed only on masked cells and the masked cell's value cannot leak into its own prediction. |
  | Classic DAE (reconstruct the noisy x from a corrupted x) | target = noisy x; the network sees its own target cell | No, as a denoiser. Without J-invariance it can learn identity-like maps. With added noise it becomes Noisier2Noise/R2R, which needs σ known. |
  | SURE, R2R, Noisier2Noise | known Gaussian σ (per row here) | Only with σ̂_row estimated per row. This feeds the label shortcut into the denoiser (see Q3). Not recommended. |
  | SCARF / contrastive | none | Produces embeddings, not denoised columns. Invariance to σ is not guaranteed. |
- Per-column SNR is about 0.009. Even the Bayes shrinkage of a single noisy cell recovers only about SNR/(1+SNR) ≈ 0.9% of that column's signal variance. Averaging the duplicate pair halves the noise variance, which only roughly doubles that figure. So almost all recoverable signal must come from cross-column structure (from C, and from pooling many noisy columns), not from the cell itself. This follows from the stated SNR (variance-ratio interpretation assumed) and has not been checked against the data.
- Because σ varies per row (heteroscedastic), any method with a single global noise variance (plain SURE, R2R with fixed σ) is misspecified. Noise2Noise and Noise2Self need only zero-mean, independent noise, which still holds under per-row σ.

### Gaps
- TabNet pretraining (Arik & Pfister) was not checked. It is a masked-feature reconstruction objective like VIME, but I did not verify its loss details.
- I found no primary source that applies Noise2Self/Noise2Noise to **heteroscedastic, row-level noise in tabular features** specifically.
- Exact R2R and SURE formulas were not fetched. The claim that they require known σ comes from the abstracts/summaries and is standard, but I did not re-verify it against the equations here.

---

## Q2. J-invariance: why predicting a noisy column from other columns is a valid unsupervised denoiser, and what it converges to when the "others" are the clean block

### Takeaway
With noise that is zero-mean and independent of everything the predictor sees, minimizing E‖f(x_{J^c}) − x_J‖² has the same minimizer as the clean-target loss. That minimizer is E[s_J | x_{J^c}]; the self-supervised loss equals the clean loss plus a constant noise term. If the predictor sees only the clean columns C, it converges to E[s_J | C]. That is a deterministic function of C, so it carries no information about σ (hence about the shortcut) beyond what C already holds. It also adds no information about the label beyond C (see Q5).

### Cited Findings
- In Noise2Self, the optimum of the self-supervised loss among J-invariant functions is f*(x)_j = E[x_j | x_{−j}] (§3.1). For a J-invariant f, "f(x)_j and x_j give two uncorrelated estimators of y_j" (§3.2). The self-supervised loss at the optimum decomposes into noise variance plus Var(y_j | x_{−j}) (§3.2). — [Batson & Royer 2019, ar5iv](https://ar5iv.labs.arxiv.org/html/1901.11365)
- Applying the trained network to the full input (including x_j) performed "about 0.5 dB better than the 𝒥-independent version" in their experiment (§5.4). Combining f(x)_j with x_j can also help (§3.2). These are the non-invariant refinements that re-introduce the noisy cell. — [Batson & Royer 2019, ar5iv](https://ar5iv.labs.arxiv.org/html/1901.11365)
- The fetch tool did not surface the exact statement of the "self-supervised loss = supervised loss + noise variance" proposition. The ar5iv rendering placed Proposition 1 as a Gaussian-comparison result. Treat the proposition numbering as **unverified**; the decomposition itself is derived below.
- The Noise2Noise L2 argument (same optimum when target expectation is unchanged) is the same mechanism. — [Lehtinen et al. 2018 §2](https://ar5iv.labs.arxiv.org/html/1803.04189)

### Inferences (derivation; mine, standard)
- Let x_J = s_J + n_J with E[n_J | s, x_{J^c}] = 0, i.e. noise in J is zero-mean and independent of the inputs x_{J^c} and of s. For any f that depends only on x_{J^c}:
  E‖f(x_{J^c}) − x_J‖² = E‖f − s_J‖² + E‖n_J‖² − 2E[(f − s_J)ᵀ n_J].
  The cross term is 0, since f and s_J are functions of (s, x_{J^c}) and E[n_J | s, x_{J^c}] = 0. So the noisy-target loss equals the clean-target loss plus a constant, the argmin is the same, and it equals E[s_J | x_{J^c}].
- **Heteroscedastic case.** The constant becomes E[σ²_row]·|J|. It does not depend on f, so the argmin is still unchanged. Rows with large σ only add variance to the gradient estimate (Lehtinen's finite-data remark). Optionally, weight the loss by 1/σ̂² to reduce that variance. Caution: this uses σ̂ during training only, not as an input.
- **When the inputs are the clean block C only:** f* = E[s_J | C]. Two consequences:
  1. Leakage-free by construction. The output is a measurable function of C, so I(f*(C); σ | C) = 0, i.e. the output is conditionally independent of σ given C. Any label information in it is already in C. There is no residual-noise path because no noisy value enters at inference.
  2. Quality is bounded by how well C predicts s_J. The ceiling is R²(s_J | C). It can be estimated without clean data: the noisy-target R² equals R²(s_J|C)·SNR/(1+SNR). Rescaling by the known noise variance, or by the Noise2Noise covariance between the duplicate columns, recovers the clean R².
- **When the inputs include other noisy columns** (Noise2Self within the block, e.g. masking half of N to predict the other half): f* = E[s_J | C, x_{N∖J}]. This can extract more signal by pooling many weak columns. But it now sees noisy cells whose spread encodes σ, so the output can depend on σ (see Q3). E[s_J | C, x_{N∖J}] is itself a posterior mean whose shrinkage depends on σ.
- **Duplicate pair (200–212 ↔ 213–225):** Cov(x_{200+k}, x_{213+k}) = Var(s) exactly, because the noise is independent. This gives an unbiased per-column estimate of the signal variance and lets you validate any denoiser's MSE against s without clean data. A Noise2Noise target such as f(C) → x_{213+k}, scored on x_{200+k}, is an unbiased clean-MSE estimate up to a constant.

### Gaps
- No source fetched gives a formal treatment of Noise2Self with **row-dependent** noise variance. The derivation above is mine and is standard. A reader should check it.
- Whether R²(s_J | C) is high in this dataset is an empirical question I have not tested. In original UCI-HAR many features are highly redundant, but I did not verify which original features map to columns 65–265.

---

## Q3. Shortcut learning and noise-level leakage: how can a denoiser leak the label, and how to test for it?

### Takeaway
σ_row is a textbook shortcut in the Geirhos sense: a decision rule that works on the benchmark but may fail to transfer. Any denoiser whose inference input includes noisy cells can encode σ in its output, either deliberately (learned shrinkage depends on σ) or through residuals (leftover noise variance scales with σ). Probes on the output, and interventions that re-noise rows at another class's σ, are the right tests. Adversarial "removal" during training is known to be incomplete, so verification must use a separate post-hoc probe.

### Cited Findings
- Geirhos et al. define shortcuts as "decision rules that perform well on standard benchmarks but fail to transfer to more challenging testing conditions, such as real-world scenarios". They offer recommendations for model interpretation and benchmarking. — [Geirhos et al. 2020, Nat. Mach. Intell. 2:665–673, arXiv 2004.07780](https://arxiv.org/abs/2004.07780); [Springer DOI page](https://link.springer.com/article/10.1038/s42256-020-00257-z) (the exact text of their o.o.d.-testing recommendation was not visible in the abstract fetch; **unverified detail**)
- Elazar & Goldberg (EMNLP 2018) found that protected attributes are encoded in intermediate representations. Adversarial training drove the in-training adversary to chance, yet a fresh post-hoc probe could still recover the attributes, and "none of the methods fully succeed in removing all demographic information". They warn: "Do not rely on the adversarial training to achieve invariant representation to sensitive features." — [Elazar & Goldberg 2018, arXiv 1808.06640](https://arxiv.org/abs/1808.06640v2); [ACL Anthology D18-1002](https://aclanthology.org/D18-1002/)
- Noise2Self §5.4: feeding the noisy cell back in (non-J-invariant inference) improved PSNR. That is exactly the step that would re-open a σ-dependent path in our setting. — [Batson & Royer 2019](https://ar5iv.labs.arxiv.org/html/1901.11365)

### Inferences (leakage mechanisms and tests; mine)
- **Leak paths when the input includes noisy cells:**
  1. **Residual noise.** Output = ŝ + r with Var(r) ∝ σ². The row variance of the output (or of output − f(C)) is a σ estimator. Even a linear shrinkage ŝ_j = α·x_j leaks α²σ².
  2. **σ-adaptive shrinkage.** The Bayes-optimal posterior mean E[s | x] shrinks more when σ is large. A network can infer σ from the input row's spread (the sample variance of 201 cells estimates σ² very precisely: relative SE ≈ √(2/201) ≈ 10%). It then produces outputs whose magnitude or "flatness" encodes σ.
  3. **Nonlinear statistics.** Any function of the noisy cells can encode ‖x_N‖², kurtosis, and so on. A large MLP or autoencoder can pass σ through a hidden unit that a downstream classifier reads.
  4. **Training-side leakage.** σ̂-weighted losses, or SURE/R2R/Noisier2Noise with per-row σ̂, make σ an explicit input. This is acceptable only if σ̂ is not given at inference and the output passes the tests below.
- **Leak-free-by-construction option:** use only C as inference input, f(C) ≈ E[s_N | C]. The output cannot carry σ beyond what C carries. Remaining risk: if C itself correlates with σ through the label, a probe on f(C) will predict σ above chance. That is legitimate label signal, not a shortcut. Test it by comparing against a probe on C alone. Leakage = probe(f(C)) exceeds probe(C) beyond what C explains, which by the data processing inequality cannot happen for an optimal probe.
- **Tests:**
  1. **σ-probe.** Fit a regressor or classifier from denoised output (and from output minus f(C)) to σ̂_row or the label, with held-out evaluation. Compare against probing C only. Any lift over C means leakage. Use a fresh, flexible probe (e.g. gradient boosting), per Elazar & Goldberg's finding that training-time adversaries under-report.
  2. **Within-class σ-probe.** Inside one class, σ is fixed by construction, so this probe should be at chance. Better: **counterfactual re-noise**. For a row, estimate ŝ (or use f(C)), re-add fresh N(0, σ'²) at each other class's σ', run the denoiser and then the downstream classifier, and check that predictions and outputs don't change. Report the flip rate and ‖Δoutput‖.
  3. **Permutation test.** Shuffle σ across rows (re-noise with a random class's σ) and retrain or evaluate the downstream model. Accuracy should not fall if the features are σ-free.
  4. **Moment checks.** Correlation of row-wise output variance or ‖output‖ with σ̂ should be about zero.
- **Domain-shift framing:** on a hidden test device the σ↔label mapping may differ or vanish. A model that uses σ would then degrade arbitrarily. Device heterogeneity in HAR is documented (Q4).

### Gaps
- I found no paper that studies label leakage through the **noise level of a denoising input** specifically. The mechanisms and tests above are my reasoning, built on the cited general shortcut and probing literature.
- I did not fetch INLP (Ravfogel et al. 2020) or other concept-erasure methods; they are relevant for linear removal of σ-directions but not verified here.

---

## Q4. HAR or sensor-data papers that denoise features with autoencoders and report gains, especially cross-device / cross-subject

### Takeaway
There are HAR papers using stacked denoising autoencoders that report high accuracy. I found none that isolates a cross-subject or cross-device gain attributable to a plain denoising autoencoder, so evidence for an upside under domain shift is thin. Device heterogeneity in HAR is well documented, which supports treating σ as device-specific.

### Cited Findings
- **Gao et al. (Sensors 2019), SDAE + LightGBM for HAR.** They frame sensor noise as a main cause of low accuracy and use SDAE reconstruction to reduce it. — [PMC6412893](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412893) (from search summary; I did not fetch the numbers)
- **Ni et al. (Sensors 2020), stacked denoising autoencoders on wearables.** They report 94.88% overall accuracy on three activity types. The focus is transitional activities and imbalance, not subject generalization. — [PMC7570862](https://pmc.ncbi.nlm.nih.gov/articles/PMC7570862) (search summary; **unverified** detail)
- **arXiv 2303.04636 (robust multimodal fusion, OPPORTUNITY).** It reports autoencoder-based denoising improving accuracy on corrupted data, with a small gain for one variant (~1.10%) and mixed per-activity effects. The evaluation is not subject-independent. — [arXiv 2303.04636](https://arxiv.org/pdf/2303.04636) (search summary; **unverified**)
- **arXiv 2007.06831 (spectrum-guided adversarial disparity learning).** It uses a denoising/adversarial autoencoder structure to remove subject-specific variation, with subject-independent evaluation. I did not obtain the numbers. — [arXiv 2007.06831](https://ar5iv.labs.arxiv.org/html/2007.06831)
- **Stisen et al. (SenSys 2015), "Smart Devices are Different".** 36 devices across 13 models from 4 manufacturers. Sensor heterogeneity degrades activity recognition, by different amounts per device and per technique. They propose a clustering-based mitigation. The data is released as UCI HHAR. — [ACM DOI 10.1145/2809695.2809718](https://www.doi.org/10.1145/2809695.2809718); [UCI HHAR dataset](https://archive.ics.uci.edu/ml/datasets/Heterogeneity%2bActivity%2bRecognition)
- A 2024 review covers ML techniques for HAR under data heterogeneity. — [arXiv 2403.15422](https://arxiv.org/pdf/2403.15422) (not fetched)

### Inferences
- The HAR DAE papers denoise **raw signals or learned representations** under generic noise, not engineered features with label-correlated noise. Their gains do not transfer directly to our setting.
- Stisen et al. supports the premise that noise characteristics are device-dependent, which is why σ should be treated as non-transferable.

### Gaps
- No primary source found that reports cross-device gains from autoencoder denoising of **UCI-HAR 561-feature vectors**.
- Numeric results from the PMC/arXiv HAR papers above were taken from search summaries, not full-text reads.

---

## Q5. Expected upside: can any denoiser add information if the clean signal is a function of the clean columns? (data processing inequality)

### Takeaway
No. If s_N = g(C) exactly, or more generally the label Y ⟂ s_N | C, then by the data processing inequality the denoised block f(C) adds zero information about Y beyond C. Gains can only be practical (easier features for the downstream model, regularization), not information-theoretic. Any denoiser that uses the noisy cells can add information only to the extent that s_N carries label information not in C. It also risks adding σ, the shortcut.

### Cited Findings
- No external source fetched for the DPI statement itself. It is a standard textbook result (Cover & Thomas, *Elements of Information Theory*, Thm 2.8.1): for a Markov chain Y → X → Z, I(Y;Z) ≤ I(Y;X). Citation from memory; **not re-fetched in this session**.
- Noise2Self's decomposition (§3.2) shows the J-invariant optimum's residual includes Var(y_j | x_{−j}). If that term is about 0 (signal fully predictable from the other columns), the J-invariant denoiser is already optimal, and the noisy cell itself adds nothing. — [Batson & Royer 2019](https://ar5iv.labs.arxiv.org/html/1901.11365)

### Inferences
- **Case A: s_N is a deterministic function of C.** Then (C, f(C)) contains exactly the information of C, so I(Y; C, f(C)) = I(Y; C). A denoiser is at best a feature-engineering convenience: it hands the classifier a precomputed E[s_N|C]. Dropping columns 65–265 entirely loses nothing about Y (in the information sense) and removes the σ shortcut completely.
- **Case B: s_N carries extra label information not in C.** Then the only route to it is through the noisy cells x_N. The per-cell SNR is about 0.009, though pooling 201 columns could recover some aggregate signal if label-relevant directions span many columns. But any f(x_N) is also a channel for σ. Extracting the extra information without σ needs a feature that is invariant to σ, for example a direction normalized by the row's own noise estimate. Even then, normalization by σ̂ changes the feature's scale across classes, so leakage tests (Q3) are mandatory.
- **Practical test of which case holds:** regress each x_j (j ∈ N) on C with cross-validation. Using the duplicate pair, estimate the clean R² (noisy R² divided by the known reliability SNR/(1+SNR), or use Cov(x_{200+k}, x_{213+k}) as the signal variance). If the clean R² is ≈1, Case A holds and denoising cannot add information. Also compare downstream accuracy with C only against C + f(C) against C + raw N under a σ-scrambled evaluation (re-noise at a random class's σ).
- **Latency:** f(C) as a linear/ridge map or small MLP from 360 to 201 dims costs about 72k MACs per row, well within the sub-ms budget. This is an estimate, not benchmarked.

### Gaps
- Whether Case A or B holds for this dataset is unverified. In original UCI-HAR, many of the 561 features are deterministic transforms of the same underlying signals (time vs. frequency domain, mean/std/mad/max of the same axis), which would favor Case A. I did not verify which original features occupy columns 65–265.
- I found no published work quantifying the "denoise vs. drop" trade-off for label-correlated noise blocks.
