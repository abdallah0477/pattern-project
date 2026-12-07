# Research-track decision (T1 plan, Step 6)

**Decision: do not submit a research-track proposal on the per-row block-normalization proposition.** Step 6 was conditional on gap 2a finding the idea new, and it did not.

## Why

1. **The math is known.** The novelty check (`research/t1_gap_novelty_gain.md`, 2a) found both halves of the proposition stated before:
   - Layer Normalization (Ba et al. 2016) states that it is invariant to re-scaling a single case and to a shift shared by all units of that case. Its Table 1 lists this, and the note marks it as read in full.
   - Instance Norm and Group Norm apply the same per-sample operator over channel groups.
   - Z-normalization in time-series mining (Rakthanmanon et al. 2012) and SNV in chemometrics (Barnes et al. 1989) make the same offset/scale argument. SNV does it row-wise on tabular spectra.

   The proof is one line, so there is no theorem to contribute.
2. **What remains is an application.** We diagnose a shifted block of precomputed HAR features from two devices, apply GN-style per-row normalization only to that block, and run single-sample inference with a stress test. I found no prior work that combines all of these, but the search was limited: web search, a few full texts, no Google Scholar citation-graph traversal and no IEEE/ACM full-text search. "Apply known normalization to a diagnosed block" is an engineering contribution, not a research one.
3. **The evidence base is thin for a paper.**
   - We have one dataset and two devices.
   - The A/B shift looks synthetic: about −12.5, which is 4-35 feature standard deviations and not physical.
   - The exact guarantee covers only a shared offset and a positive scalar gain on a block. Section 2b shows that real sensor gain acts as g, g² or 1 on different derived features, so it breaks this structure.
   - In our stress test, per-row methods alone collapse when shifts hit other blocks (worst cases 17-31%).
4. **Opportunity cost.** Teams on the research track drop out of the leaderboard. Our leak-free pipeline currently gives about 96.9% (A→B) and 96.5% (B→A) cross-device with LR: centre cols 15-64 per row, drop the class-dependent noise block 65-265; see `research/T1_decisions.md`. That is a strong leaderboard position to give up for a weak novelty claim. The earlier 97.5% / 98.8-99.0% figures kept the noise block and are likely inflated by that shortcut.
5. **The data has injected artifacts.** It contains a second injected artifact, the noise block whose std grows with the class. Any paper built on this dataset would need to separate real invariance gains from shortcut effects first, which weakens it further as a research testbed.

The proposition still belongs in the report. It is presented as a known property that we cite (LayerNorm, GroupNorm, SNV) and apply, with its limits stated (`report/t1_sections.tex`, Section "Invariance of Per-Row Block Normalization").

## What would be needed to reconsider

Only the "automatic discovery of calibration-shift blocks plus group-wise per-row normalization for tabular cross-device domain generalization" angle might be publishable. Before anyone claims it:

1. **A deeper prior-art search**, in particular:
   - **Chemometrics calibration transfer.** Direct Standardization (DS), Piecewise DS (PDS), SNV/MSC combined with instrument standardization, and slope/bias correction. These methods already map one instrument onto another, sometimes per spectral window, which is close to "per-block correction".
   - **Genomics and proteomics batch effects.** Per-sample median centering or quantile normalization of arrays, ComBat, RUV, and sub-group (probe-set or channel) normalization.
   - **Compositional data / microbiome.** CLR and related log-ratio transforms, which per-sample center log-values.
   - **HAR full-text search** (IEEE Xplore, ACM DL, Google Scholar forward citations of Stisen 2015 and of UCI-HAR) for per-sample normalization of UCI-style feature vectors.
   - **Tabular DG / shift benchmarks** (TableShift, Wild-Tab) and learned feature-grouping networks.
2. **A tabular calibration-shift benchmark.** Several tabular datasets with known feature groups, and with injected per-group offsets, gains, g/g² mixtures and per-column perturbations. The baselines would be per-feature scalers, dropping the group, adversarial-validation feature removal, CORAL/DANN, AdaBN-style test statistics and augmentation. This would show whether automatic block discovery plus per-row normalization helps beyond HAR.
3. **Real multi-device data.** Rebuild the 561 features from raw HHAR (36 devices) or another multi-device dataset and test whether real device shifts have any block structure that per-row normalization can exploit. Our A/B shift does not answer this, because it is likely synthetic.
4. **A method contribution beyond the known operator.** One example is a principled block-discovery algorithm with guarantees: detect groups with a shared shift, decide between centering and standardization, and handle mixed-homogeneity blocks (for instance, log-transform the scale-type features so that a gain becomes a shared offset).
5. **Instructor input.** Ask whether the instructor would accept an application/benchmark paper rather than a new method. The project brief asks for "a novel contribution related to robust pattern recognition or domain generalization".

Until items 1-2 are done and still show a gap, the team stays on the standard leaderboard track.
