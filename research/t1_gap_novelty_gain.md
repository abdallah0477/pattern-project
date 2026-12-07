# T1 gap closure: 2a (novelty of per-row block normalization) and 2b (real sensor gain and offset)

Written 2026-12-07 for T1 plan Step 2 (gaps 2a and 2b).

**Source labels used below:**
- **[READ]**: I read the primary text this session (PDF converted with `pdftotext`, or the HTML page).
- **[ABSTRACT]**: I read only the abstract or landing page.
- **[SNIPPET]**: the claim comes only from search-engine snippets or summaries. Verify before quoting in the report.
- **[MEMORY]**: a well-known reference that I did not open this session.
- **[INFERENCE]**: my own reasoning, not a sourced claim.

---

## 2a. Novelty check

### The proposition

For a feature group G with |G| = m, define per-row centering c(x_G) = x_G − μ(x_G)·1 and per-row standardization s(x_G) = (x_G − μ(x_G)·1) / σ(x_G). μ and σ can be the row's mean and std over G, or its median and IQR. Then:

- c(x_G + b·1) = c(x_G) for any scalar b.
- s(a·x_G + b·1) = s(x_G) for any scalars a > 0 and b.

The proof is one line: μ and median are affine-equivariant, and σ and IQR are scale-equivariant and shift-invariant.

### What the literature already says

1. **Layer Normalization (Ba, Kiros & Hinton 2016) [READ, Table 1 on ar5iv].** LN computes μ and σ "over all the hidden units in the same layer" for a single training case, so the statistics "do not depend on the mini-batch". Its Table 1 marks LN as invariant to **"single training case re-scaling"** and to **"weight matrix re-centering"**.
   - Weight-matrix re-centering adds the same scalar to every summed input of one case. That is exactly our x → x + b·1 at the pre-normalization layer.
   - The text says: "layer normalization is invariant to re-scaling of individual training cases".
   - **So both halves of our proposition (shared per-case shift, positive per-case scaling) are stated in the LN paper**, for the vector of hidden pre-activations. https://ar5iv.labs.arxiv.org/html/1607.06450
2. **Instance Normalization (Ulyanov, Vedaldi & Lempitsky 2016) [SNIPPET].** IN normalizes each image (per channel) by its own statistics, applies the same operation at test time, and is motivated as removing "instance-specific contrast information". Contrast is an affine change of intensities. https://arxiv.org/abs/1607.08022
3. **Group Normalization (Wu & He, ECCV 2018) [SNIPPET].** GN "divides the channels into groups and computes within each group the mean and variance", per sample and independent of the batch. Structurally, GN over a chosen channel group is exactly our "per-row normalization over a feature block". GN fixes the groups a priori; we choose them from a device-shift diagnosis. https://arxiv.org/abs/1803.08494
4. **Z-normalization in time-series mining (Rakthanmanon et al., KDD 2012) [READ].**
   - The paper states "Time Series Subsequences must be Normalized".
   - UCR datasets increase their error rate "by at least 50% if we vary the offset and scale by just ± 5%".
   - It is "not sufficient to normalize the entire dataset". Each subsequence must be normalized individually.
   - This is the classical per-instance offset/scale invariance argument, made over the time axis. https://www.cs.ucr.edu/~eamonn/SIGKDD_trillion.pdf
5. **RevIN (Kim et al., ICLR 2022) [ABSTRACT + repo README snippet].** RevIN applies per-instance (per-sequence, per-variable) mean/std normalization to the input to counter distribution shift in forecasting, then de-normalizes the output.
   - Critique [ABSTRACT]: Berthelier et al. (arXiv 2603.11869, 2026), "On the Role of Reversible Instance Normalization", report through ablations that "several of its components are redundant or even detrimental". I did not read which components.
   - https://openreview.net/forum?id=cGDAkQo1C0p, https://github.com/ts-kim/RevIN, https://arxiv.org/abs/2603.11869
6. **SNV, the Standard Normal Variate (Barnes, Dhanoa & Lister 1989, Applied Spectroscopy 43(5):772-777) [SNIPPET].** SNV is a **row-wise standardization of a feature vector (one spectrum)** with that row's own mean and std, used to remove multiplicative scatter and offset effects between samples and instruments.
   - This is the closest *tabular, row-wise* precedent. Chemometrics has used it for 35+ years.
   - A later instrument-standardization patent applies SNV after standardization so that spectra from two instruments become "very similar" [SNIPPET].
   - https://cir.nii.ac.jp/crid/1360855571054640640 and the prospectr vignette https://cran.nics.utk.edu/cran/web/packages/prospectr/vignettes/bb-pre-processing-spectral-data.html
7. **Centered log-ratio (CLR) in compositional data / microbiome (Aitchison 1986) [MEMORY + SNIPPET].** CLR is per-sample centering of log-values. It makes a sample invariant to its unknown total scale, because a multiplicative factor becomes an additive shift shared across features, which centering removes.
   - This is relevant to 2b: taking logs of energy-type features would turn a sensor gain into a shared offset.
   - https://bioconductor.org/books/release/OMA/pages/transformation.html
8. **HAR-specific uses of instance normalization:**
   - *DisCovHAR* (Chen, Odema et al., IEEE IoT-J 2025, DOI 10.1109/JIOT.2025.3551263) [ABSTRACT]. It adds "an instance normalization (IN) layer to explicitly capture shift-invariant features without additional feature engineering preprocessing", inside a contrastive transformer on raw windows. Its evaluation covers subject and position shift, not device calibration. https://par.nsf.gov/servlets/purl/10665815
   - *HAROOD* (Lu, Zhu & Wang 2025) [SNIPPET]. It lists instance-level normalization among domain-invariance approaches, and cross-device is one of its 4 shift types. https://arxiv.org/abs/2512.10807
   - *NOTE / IABN* (Gong et al., NeurIPS 2022) [cited in T1_deep_research.md, not re-read]. Instance-aware BN that degenerates to per-instance normalization. https://arxiv.org/abs/2208.05117
9. **Tabular per-row normalization for domain shift [SEARCHED, NOTHING FOUND].** The searches covered "per-row normalization tabular domain shift", "sample-wise normalization tabular", "per-sample normalization handcrafted features device shift" and "feature grouping normalization tabular".
   - They returned tabular shift benchmarks: TableShift (https://arxiv.org/abs/2312.07577) and Wild-Tab.
   - They returned learned feature-grouping networks: DANets (https://arxiv.org/abs/2112.02962) and Group-Connected MLP (https://arxiv.org/abs/1912.09600).
   - **None of them** applies per-row normalization over a *discovered* feature group to cancel a device shift.
   - I also found no paper on automatic discovery of "calibration-shift blocks" followed by group-wise per-row normalization.

### Verdict for 2a

- **The mathematical property is NOT new. Present it as a known property that we cite and apply, not as a theorem we contribute.**
  - The LN paper states both invariances explicitly for a single training case (Table 1: single-case re-scaling; weight-matrix re-centering = shared per-case shift).
  - IN and GN are the same operator over a channel/group subset.
  - Z-normalization (Rakthanmanon 2012) and SNV (Barnes 1989) are the same per-instance offset/scale argument in time-series mining and in row-wise tabular spectroscopy.
  - Our "proposition" should be written as: "a direct consequence of the shift/scale equivariance of the mean and std (cf. LayerNorm's invariance to re-centering and re-scaling of a single case [Ba 2016], GroupNorm [Wu & He 2018], SNV [Barnes 1989])". The short proof can stay in the report as a self-contained justification.
- **The specific application appears novel within my search limits, but only as an application/engineering contribution.** I found no prior work that combines all four of the following:
  - (i) diagnosing, from two training devices, a contiguous block of *precomputed tabular HAR features* that carries a shared additive calibration shift (mean-difference plateau + adversarial validation);
  - (ii) applying GN-style per-row centering/standardization only over that block, as fixed preprocessing for a classical (linear) classifier;
  - (iii) strictly single-sample (no test batch statistics) cross-device inference;
  - (iv) a stress-test benchmark for unseen-block shifts.
- **This is not strong enough to claim as a research novelty.** It is a well-motivated, provably correct reuse of known normalization. A research-track proposal (T1 plan Step 6) should not claim the invariance as new. Only the *automatic block discovery + group-wise per-row normalization for tabular cross-device DG* angle is potentially publishable, and that would need a much more thorough search (Google Scholar/IEEE full-text, chemometric calibration-transfer literature such as PDS/DS, and batch-effect correction in genomics) before anyone claims it.
- **Search limits:** I used web search snippets and a few full texts only. I had no Google Scholar citation-graph traversal and no IEEE/ACM full-text search. Chemometrics calibration transfer and genomics batch-effect work (e.g. per-sample median centering of arrays) likely contain further close analogs that I did not check. The HAR literature is large, so a paper doing per-sample normalization on UCI-HAR-style features may exist undetected.

### Closest prior works and how ours differs

| Work | What it does | Difference from ours |
|---|---|---|
| Layer Norm (Ba et al. 2016) | Per-case normalization over all hidden units. States invariance to per-case re-scaling and to weight re-centering (shared per-case shift). | Same math. It normalizes inside a network over all units, for optimization speed. We apply it to a selected input feature block, for device shift. |
| Group Norm (Wu & He 2018) | Per-sample normalization within fixed channel groups. | Same operator. Our group is discovered from a device-shift diagnosis on tabular features, not fixed a priori, and is used without learned affine parameters. |
| SNV (Barnes et al. 1989) | Row-wise standardization of each spectrum, removing multiplicative and additive nuisance across samples and instruments. | Closest tabular row-wise analog. It applies to a whole homogeneous spectrum. Our feature vector is heterogeneous, so we only normalize the shifted sub-block. |
| Z-normalization / RevIN (Rakthanmanon 2012; Kim et al. 2022) | Per-instance mean/std normalization over time for raw series, against offset/scale and distribution shift. | Normalizes over the time axis of a raw signal. Ours is over a block of precomputed statistics, after feature extraction. |
| DisCovHAR (2025) / NOTE-IABN (2022) | Instance normalization layers inside deep HAR models for shift robustness. | Deep, raw-window, learned, no exactness claim. Ours is a closed-form preprocessing step on 561-d tabular features with an exact invariance for one shift family. |

**Caveat for the report [INFERENCE]:** the invariance is exact only when the shift is *shared* across the block (b·1, scalar a). Section 2b shows that real gains do not produce shared shifts on most derived features. Per-row normalization therefore does **not** make the model invariant to realistic sensor gain in general. The guarantee is exactly the synthetic block shift seen between A and B.

---

## 2b. Real sensor calibration errors

### Datasheet specifications (typical, 1-sigma-like "typ" values unless min/max stated)

| Part (used in phones) | Accel zero-g offset | Accel sensitivity error | Gyro zero-rate offset | Gyro sensitivity error | Source |
|---|---|---|---|---|---|
| Bosch BMI160 (rev 0.8, 2015) | ±25 mg component; **±40 mg soldered**; ±70 mg after MSL; **±150 mg over lifetime**; drift ±1.0 mg/K | min/max sensitivity 15729-17039 LSB/g around 16384 → **±4.0%** (min/max); ±0.03 %/K | **±3 °/s** | min/max 63.6-67.6 around 65.6 LSB/(°/s) → **±3.0%**; ±0.02 %/K | [READ] https://cdn.sparkfun.com/assets/3/f/e/0/7/bst-bmi160-ds000-07.pdf (Tables 2-3) |
| Bosch BMI270 (rev 1.6, 2026) | **±20 mg** soldered, over lifetime; ±0.25 mg/K | **±0.4%** (8 g) | **±0.5 dps** | **±2%** (±0.4% after CRT self-calibration) | [READ] https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi270-ds000.pdf |
| ST LSM6DS3 (DocID026899 Rev 4, 2015) | **±40 mg**; ±0.5 mg/°C | initial tolerance not listed; ±1% over −40..85 °C | **±10 dps** | ±1.5% over temperature | [READ] https://cdn.sparkfun.com/assets/learn_tutorials/4/1/6/DM00133076.pdf (Table 3) |
| InvenSense MPU-9255 (MPU-6500 family die; DS-000007 rev 1.0) | **±60 mg (X,Y), ±80 mg (Z)**; ±1.5 mg/°C | **±3%** initial; ±0.026 %/°C | **±5 °/s** initial; ±30 °/s over temperature | **±3%** at 25 °C; ±4% over temperature | [READ] https://web.stanford.edu/class/ee267/misc/MPU-9255-Datasheet.pdf |
| MPU-6500, ICM-42605 | — | — | — | — | Could not download (bot protection / redirect). Not verified. MPU-9255 is used as a same-family proxy [INFERENCE that the specs are similar]. |
| TDK ICM-20690 (Xiaomi Mi8) | ±40 mg board-level | ±1% at 25 °C | — | — | [SNIPPET] https://www.unibw.de/lrt9/lrt-9.2/preprints/2021_iss_paper_mohamedbochkati.pdf |

Cross-axis sensitivity is 1-2% for all of these parts. Accelerometer nonlinearity is ±0.5 %FS.

### Measured smartphone populations

- **Kos, Tomažič & Umek, Sensors 2016 [READ, Table 1].** 116 devices, 61 models, 13 manufacturers, measured while stationary. Absolute bias:

  | Statistic | Accel X / Y / Z (mg) | Gyro X / Y / Z (mrad/s) |
  |---|---|---|
  | Mean | 14.3 / 14.6 / 25.3 | 9.4 / 8.7 / 6.1 |
  | Median | 10.0 / 9.9 / 18.5 | 3.1 / 4.3 / 2.8 |
  | 95th percentile | 43.6 / 45.9 / 71.1 | 40.5 / 35.4 / 28.2 (≈1.6-2.3 °/s) |
  | Maximum | 90.9 / 82.7 / 161.0 | 142.7 / 81.7 / 158.2 (≈9 °/s) |

  Noise also differs strongly between models. The paper did not measure scale factor. https://www.mdpi.com/1424-8220/16/4/477
- **Das, Borisov & Caesar, arXiv 1503.01874 (2015) [READ].** 30 lab phones, six-position calibration with model a^M = O + S·a. Fig. 11 (accel, z-axis) shows devices "scattered all over". The gain axis spans **0.96-1.04** and the offset axis −1.2 to 0.8 (units not stated; the formula uses g, so likely m/s², i.e. about ±0.1 g [INFERENCE]). Fig. 13 (gyro, z-axis) has a gain axis of **0.96-1.07** and an offset axis of −0.03 to 0.05 (likely rad/s).
  - These are the **plot-axis extents**. I could not read the individual points from the text.
  - The paper also shows that the accelerometer mean is the most device-identifying feature, and that calibration cuts fingerprint F-score by about 30%. In other words, offset is what makes devices distinguishable.
  - https://arxiv.org/abs/1503.01874
- **Stisen et al., SenSys 2015 (HHAR) [ABSTRACT + secondary SNIPPETs].** 36 devices, 13 models, 4 manufacturers. Heterogeneity "impair[s] HAR performances significantly". A secondary source lists sensor bias, sampling rate and sampling-rate instability among the studied factors.
  - I could not access the full text, so **no per-device bias numbers from Stisen are verified**. Gap 2d should retrieve them through the library.
  - https://doi.org/10.1145/2809695.2809718

### Sampling-rate heterogeneity

- HHAR devices were "sampled at the highest frequency the respective device allows" [READ, UCI page]. Per SelfAct [SNIPPET], the maxima are Galaxy S3 mini 100 Hz, S3 150 Hz, Nexus 4 200 Hz, Galaxy S+ 50 Hz, LG Watch 200 Hz and Galaxy Gear 100 Hz. That is a **4× spread**. https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition, https://arxiv.org/abs/2304.09530
- Fomichev et al. (2019) [SNIPPET] report the actual IMU rate "deviating by up to 10% from the set value" on phones of the same model. https://arxiv.org/abs/1911.07486
- UCI HAR (the 561-feature set our data appears to follow [INFERENCE]: feature 0 has mean 0.274, close to UCI's tBodyAcc-mean-X) used a constant 50 Hz, 2.56 s windows (128 samples), and Butterworth body/gravity separation [READ, UCI page]. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

### From raw-sensor gain and offset to our 561 derived features [all INFERENCE]

Model one axis as x_m(t) = g·x(t) + o, with gain g ≈ 1 ± 0.04 and offset o. UCI-style features are computed after a low-pass/high-pass split into gravity and body components and after a 50 Hz resampling.

| Feature type (UCI naming) | Effect of gain g | Effect of offset o |
|---|---|---|
| Body-acc mean, std, mad, max, min, iqr, sma, range; FFT magnitudes | × g (linear) | Mostly removed by the high-pass body/gravity split. Body features are nearly offset-free. |
| Gravity-acc mean, max, min | × g | **+ o**: this is where calibration offset lands, as a pure additive shift |
| energy(), bandsEnergy() (mean of squares) | **× g²**. Not linear: a 4% gain is an 8.2% energy change. | Without high-pass: E[(x+o)²] = E[x²] + 2o·E[x] + o², a data-dependent shift |
| Jerk (first difference) | × g, and also scales with the sampling rate if computed as Δx without /Δt | removed (derivative) |
| Gyro features (if not high-passed) | × g on std/mean/FFT, × g² on energy | + o on mean/max/min (≈0.03-0.04 rad/s at the 95th percentile) |
| arCoeff, correlation, skewness, kurtosis, meanFreq, maxInds | **invariant** to positive per-axis gain and to offset (scale-free statistics) | invariant (correlation, AR on a centered signal) |
| Magnitude features (‖·‖) | × g if all axes share g; otherwise a nonlinear orientation-dependent mixing | gravity magnitude changes nonlinearly |
| angle() features | invariant to a common gain; changed by unequal per-axis gains or offsets (gravity direction tilts) | changed |
| entropy (histogram-based) | approximately shifted by log g, depending on the binning | depends |

Further consequences:

1. **Fixed min-max scaling breaks the shared-offset structure.** UCI HAR features are reported in its README as normalized to [−1, 1]; I did not re-verify this from the page this session. If each feature j is mapped as f_n = 2(f − m_j)/(M_j − m_j) − 1 with fixed bounds, a raw multiplicative gain g on f becomes f_n' = g·f_n + (g − 1)(M_j + m_j)/(M_j − m_j).
   - The result is a shared gain a = g plus a **per-column** offset.
   - That is **not** of the form a·x_G + b·1, so per-row standardization is only approximately invariant to realistic gains.
2. **Different features in one block scale differently** (g, g², or 1). Even without min-max scaling, a raw gain is not a scalar a on a mixed block. The proposition holds exactly only for blocks made of features of the same homogeneity degree.
3. **Taking logs helps for positive scale-type features** (std, energy, FFT magnitudes). A gain g becomes + log g (or + 2 log g for energy), which is a **shared additive offset** within each homogeneity class. Per-row centering of the log block then cancels it exactly (the CLR idea). This is a cheap extension T3 could test, but it requires knowing which columns are scale-type.
4. **The observed A-B shift is not physical in size.** −12.3 to −12.7 on block 15-135, where those features have a std of about 0.36-3.2, is roughly **4-35 feature-stds**. A physical 40-150 mg accelerometer offset would show up mainly in the gravity-mean features and would be a small fraction of their range. **The A-B shift is therefore almost certainly a synthetic, injected perturbation.** The hidden device's shift is probably also synthetic and may be of a different type, such as a gain. This motivates testing both realistic and large ranges.

### Recommended stress-test ranges (for T3; keep them disjoint from the training augmentation)

Two regimes are worth testing. Seeds and sampling must stay disjoint from the augmentation, and both mean and worst-case accuracy should be reported.

**A. Physically realistic** (grounded in the datasheets and the Kos/Das measurements; applied in feature space as the inferred effects above):

| Parameter | Typical | Severe | Basis |
|---|---|---|---|
| Relative gain, linear features | log-uniform **[0.96, 1.04]** | **[0.90, 1.10]** | Datasheets ±2-4% (plus temperature drift); Das plot extents 0.96-1.07 |
| Gain, energy-type features | the square of the linear gain: [0.92, 1.08] | [0.81, 1.21] | inference from the table above |
| Accel offset, raw | ±0.05 g | ±0.15 g | Kos 95th percentile 44-71 mg; maximum 161 mg; BMI160 ±150 mg over lifetime |
| Gyro offset, raw | ±0.04 rad/s (≈±2.3 °/s) | ±0.16 rad/s (≈±9 °/s) | Kos 95th percentile; Kos maximum; MPU ±5 °/s initial; LSM6DS3 ±10 dps |
| Sampling rate | — | 50-200 Hz | HHAR; ±10% jitter (Fomichev) |

For the accelerometer offset, the effect lands on the gravity-mean features. To express it in feature units, use the ratio of 1 g to the gravity feature's range.

The sampling-rate row cannot be simulated on precomputed features; I mention it only as a limitation.

**B. Synthetic block shifts like the one we observed** (to probe the hidden-device risk). Training augmentation already uses ±4 std on 1-3 random contiguous blocks.

- **Shared offset b·1 on a random block:** k ∈ {0.5, 1, 2, 4, 8, 16, 32} × the block's median feature std. Include k ≈ 30, because the real A-B shift is that large. Use block positions and seeds not used in augmentation.
- **Shared gain a on a random block:** a ∈ {0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5, 2.0}, i.e. log-symmetric. This tests per-row standardization versus centering.
- **Combined a·x + b·1.**
- **Out-of-proposition controls**, where the invariance does not hold:
  - per-column offsets b_j ~ N(b, (0.25·b)²);
  - mixed g/g² gains within one block;
  - additive Gaussian noise.

  These show honestly where the guarantee ends.

---

## BibTeX

```bibtex
@article{ba2016layer,
  title   = {Layer Normalization},
  author  = {Ba, Jimmy Lei and Kiros, Jamie Ryan and Hinton, Geoffrey E.},
  journal = {arXiv preprint arXiv:1607.06450},
  year    = {2016}
}
@article{ulyanov2016instance,
  title   = {Instance Normalization: The Missing Ingredient for Fast Stylization},
  author  = {Ulyanov, Dmitry and Vedaldi, Andrea and Lempitsky, Victor},
  journal = {arXiv preprint arXiv:1607.08022},
  year    = {2016}
}
@inproceedings{wu2018group,
  title     = {Group Normalization},
  author    = {Wu, Yuxin and He, Kaiming},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  pages     = {3--19},
  year      = {2018}
}
@inproceedings{kim2022revin,
  title     = {Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift},
  author    = {Kim, Taesung and Kim, Jinhee and Tae, Yunwon and Park, Cheonbok and Choi, Jang-Ho and Choo, Jaegul},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}
@article{berthelier2026revin,
  title   = {On the Role of Reversible Instance Normalization},
  author  = {Berthelier, Gaspard and Nabil, Tahar and Le Naour, Etienne and Niamke, Richard and Perlaza, Samir and Neglia, Giovanni},
  journal = {arXiv preprint arXiv:2603.11869},
  year    = {2026}
}
@inproceedings{rakthanmanon2012searching,
  title     = {Searching and Mining Trillions of Time Series Subsequences under Dynamic Time Warping},
  author    = {Rakthanmanon, Thanawin and Campana, Bilson and Mueen, Abdullah and Batista, Gustavo and Westover, Brandon and Zhu, Qiang and Zakaria, Jesin and Keogh, Eamonn},
  booktitle = {Proceedings of the 18th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining},
  year      = {2012}
}
@article{barnes1989snv,
  title   = {Standard Normal Variate Transformation and De-Trending of Near-Infrared Diffuse Reflectance Spectra},
  author  = {Barnes, R. J. and Dhanoa, M. S. and Lister, Susan J.},
  journal = {Applied Spectroscopy},
  volume  = {43},
  number  = {5},
  pages   = {772--777},
  year    = {1989}
}
@book{aitchison1986compositional,
  title     = {The Statistical Analysis of Compositional Data},
  author    = {Aitchison, John},
  publisher = {Chapman and Hall},
  year      = {1986}
}
@article{chen2025discovhar,
  title   = {{DisCovHAR}: Contrastive Attention for Human Activity Recognition Under Distribution Shifts},
  author  = {Chen, Luke and Odema, Mohanad and others},
  journal = {IEEE Internet of Things Journal},
  year    = {2025},
  doi     = {10.1109/JIOT.2025.3551263}
}
@article{lu2025harood,
  title   = {{HAROOD}: A Benchmark for Out-of-distribution Generalization in Sensor-based Human Activity Recognition},
  author  = {Lu, Wang and Zhu, Yao and Wang, Jindong},
  journal = {arXiv preprint arXiv:2512.10807},
  year    = {2025}
}
@inproceedings{gong2022note,
  title     = {{NOTE}: Robust Continual Test-time Adaptation Against Temporal Correlation},
  author    = {Gong, Taesik and Jeong, Jongheon and Kim, Taewon and Kim, Yewon and Shin, Jinwoo and Lee, Sung-Ju},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2022}
}
@article{gardner2023tableshift,
  title   = {Benchmarking Distribution Shift in Tabular Data with {TableShift}},
  author  = {Gardner, Josh and Popovic, Zoran and Schmidt, Ludwig},
  journal = {arXiv preprint arXiv:2312.07577},
  year    = {2023}
}
@inproceedings{stisen2015smart,
  title     = {Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition},
  author    = {Stisen, Allan and Blunck, Henrik and Bhattacharya, Sourav and Prentow, Thor Siiger and Kj{\ae}rgaard, Mikkel Baun and Dey, Anind and Sonne, Tobias and Jensen, Mads M{\o}ller},
  booktitle = {Proceedings of the 13th ACM Conference on Embedded Networked Sensor Systems (SenSys)},
  pages     = {127--140},
  year      = {2015},
  doi       = {10.1145/2809695.2809718}
}
@article{kos2016evaluation,
  title   = {Evaluation of Smartphone Inertial Sensor Performance for Cross-Platform Mobile Applications},
  author  = {Kos, Anton and Toma{\v{z}}i{\v{c}}, Sa{\v{s}}o and Umek, Anton},
  journal = {Sensors},
  volume  = {16},
  number  = {4},
  pages   = {477},
  year    = {2016},
  doi     = {10.3390/s16040477}
}
@article{das2015mitigate,
  title   = {Exploring Ways To Mitigate Sensor-Based Smartphone Fingerprinting},
  author  = {Das, Anupam and Borisov, Nikita and Caesar, Matthew},
  journal = {arXiv preprint arXiv:1503.01874},
  year    = {2015}
}
@misc{bosch2015bmi160,
  title  = {{BMI160} Small, Low Power Inertial Measurement Unit, Data Sheet {BST-BMI160-DS000-07}, Rev. 0.8},
  author = {{Bosch Sensortec}},
  year   = {2015},
  url    = {https://cdn.sparkfun.com/assets/3/f/e/0/7/bst-bmi160-ds000-07.pdf}
}
@misc{bosch2026bmi270,
  title  = {{BMI270} Data Sheet, {BST-BMI270-DS000}, Rev. 1.6},
  author = {{Bosch Sensortec}},
  year   = {2026},
  url    = {https://www.bosch-sensortec.com/media/boschsensortec/downloads/datasheets/bst-bmi270-ds000.pdf}
}
@misc{st2015lsm6ds3,
  title  = {{LSM6DS3} iNEMO Inertial Module Datasheet, {DocID026899} Rev 4},
  author = {{STMicroelectronics}},
  year   = {2015},
  url    = {https://cdn.sparkfun.com/assets/learn_tutorials/4/1/6/DM00133076.pdf}
}
@misc{invensense_mpu9255,
  title  = {{MPU-9255} Product Specification, {DS-000007} Rev. 1.0},
  author = {{InvenSense}},
  url    = {https://web.stanford.edu/class/ee267/misc/MPU-9255-Datasheet.pdf}
}
@inproceedings{anguita2013public,
  title     = {A Public Domain Dataset for Human Activity Recognition Using Smartphones},
  author    = {Anguita, Davide and Ghio, Alessandro and Oneto, Luca and Parra, Xavier and Reyes-Ortiz, Jorge L.},
  booktitle = {European Symposium on Artificial Neural Networks (ESANN)},
  year      = {2013}
}
@article{arrotta2023selfact,
  title   = {{SelfAct}: Personalized Activity Recognition based on Self-Supervised and Active Learning},
  author  = {Arrotta, Luca and Civitarese, Gabriele and Valente, Samuele and Bettini, Claudio},
  journal = {arXiv preprint arXiv:2304.09530},
  year    = {2023}
}
@article{fomichev2019zis,
  title   = {Zero-Interaction Security -- Towards Sound Experimental Validation},
  author  = {Fomichev, Mikhail and Maass, Max and Hollick, Matthias},
  journal = {arXiv preprint arXiv:1911.07486},
  year    = {2019}
}
```

**BibTeX caveats:**
- The DisCovHAR author list is incomplete (only two authors verified).
- The TableShift authors, Stisen page numbers, Anguita 2013 and Aitchison 1986 are from memory [MEMORY]. Check them before the final refs.bib.
- The MPU-9255 year is not stated in the extracted text.
