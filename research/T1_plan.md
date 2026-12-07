# T1 — Research & Problem Understanding: Full Plan

**Assumption (no TA input):** every test CSV is processed on its own. No statistics are pooled across test files. Everything we recommend must work on a single row.

**Starting point (already done):** deep-research report `research/T1_deep_research.md` + notes in `research_notes/Cross device HAR robustness/`.

---

## Step 1 — Verify the key facts on our own data
Script: `research/t1_analysis.py` → results in `research/t1_findings.md` (+ figures in `research/figures/`).

| Check | How | Decision it drives |
|---|---|---|
| 1a. Device classifier (adversarial validation) | Train a classifier to predict device A vs B; 5-fold ROC-AUC on (i) raw, (ii) block 15–135 centered per row, (iii) block dropped. Compare with a label-permutation null. | Shows the shift is gone after centering. If AUC stays well above 0.5, other features still reveal the device. |
| 1b. Hidden shifts | After centering, rank features by the device classifier's importance and by standardized mean difference. Also cluster features by correlation to find natural blocks. | Tells T2 if any other block needs per-row correction. |
| 1c. Offset or gain? | Per feature, fit B ≈ a·A + b using class-matched quantiles (same class, same quantile level). Report the distribution of a and b. | If a ≈ 1 everywhere, centering is enough. Otherwise T2 must also divide by the block's per-row std. |
| 1d. Offset is uniform in the block | Spread of (mean_B − mean_A) across columns 15–135; check whether the block has sub-blocks. | Validates the exact-invariance claim used in the proof. |
| 1e. Error map | Cross-device confusion matrix (A→B, B→A) after centering; top confused class pairs. | Shows whether Sitting/Standing is really the weak point → input for T3. |
| 1f. Stress-test sanity | Re-run the writer's stress test with **augmentation-disjoint** settings: different seeds, wider offsets, plus gains. | Confirms or corrects the 92.5% number before T2/T3 rely on it. |
| 1g. Figures | Per-feature mean A − mean B plot (the block shows up as a plateau); PCA/t-SNE coloured by device, before vs after centering. | Report and slides. |

## Step 2 — Fill the research gaps (literature)
Output: additions to `research/T1_deep_research.md` § "Gap closure" + `report/refs.bib`.

| Gap | Search | Done when |
|---|---|---|
| 2a. Novelty of the invariance proof (per-row block standardization is exactly invariant to the per-block affine shift a·x + b) | Google Scholar / arXiv / IEEE: "instance normalization invariance proof", "affine-invariant features sensor calibration", "per-sample normalization domain generalization tabular", RevIN, "group normalization invariance". | A clear yes/no: is it new as a *contribution*, or a known property we cite and apply? |
| 2b. Sensor gain/offset between phones | Accelerometer/gyroscope calibration error studies (bias + scale factor), Stisen 2015 numbers. | Typical ranges of bias and scale error → realistic stress-test settings for T3. |
| 2c. Sitting vs Standing fixes | Hierarchical static/dynamic HAR, gravity-angle features, pairwise specialists. | 1–2 cited methods T3 can try. |
| 2d. Full-text numbers | Stisen et al. 2015, Bento et al. 2022, NOTE/OFTTA tables. | Concrete numbers for Related Work. |

## Step 3 — Decision memo for the team
Output: `research/T1_decisions.md` (1 page).
- Final preprocessing recommendation (centering vs standardizing, which blocks), grounded in Step 1.
- Stress-test protocol parameters for T3 (ranges from 2b, disjoint from training augmentation).
- Model shortlist + Sitting/Standing fix for T3.
- Inference notes for T4 (numpy affine path, per-sample only).
- **Stand-out checklist**, each item assigned to an owner:
  - Proof / proposition → T1
  - A−B shift plot + device-classifier AUC before/after → T2
  - Robustness table (methods × shift size, mean + worst case) + McNemar tests → T3
  - Model card, leakage checklist, HF Spaces demo → T4

## Step 4 — Write the report sections
Output: `report/t1_sections.tex` + `report/refs.bib` (paste into the Overleaf course template).
- **Abstract** (draft, with placeholders for final T3 numbers).
- **Introduction**: HAR, the cross-device problem, the 16.6% → 94% finding, 3 contributions.
- **Related Work**: domain generalization (DomainBed, IRM limits, CORAL/DANN), test-time adaptation (AdaBN, TENT, NOTE, OFTTA), sensor heterogeneity (Stisen), HAR classifiers, augmentation (Um et al.), adversarial validation.
- **Problem analysis**: Step 1 findings + figures.
- **Proposition + proof**: per-row centering cancels a constant block offset; per-row standardization cancels offset and positive gain; what it does *not* cover (column-wise different offsets, noise).

## Step 5 — Discussion preparation
Output: `research/discussion_QA.md`.
- ~20 likely questions with short answers (e.g. "why not drop columns 15–135?", "why is random CV misleading?", "what if the new device changes gain?", "why logistic regression and not deep learning?", "how is time measured?").
- A 5-minute walk-through of the device-shift story that every member can give.

## Step 6 — Research-track proposal (only if 2a says it is new)
Output: `research/research_track_proposal.md` (1 page: motivation, contribution, method, evaluation plan, risks).

---

## Done when
- [ ] `t1_findings.md` with all checks 1a–1g, numbers reproducible from `t1_analysis.py`
- [ ] Gaps 2a–2d closed with citations
- [ ] `T1_decisions.md` handed to T2/T3/T4
- [ ] `report/t1_sections.tex` + `refs.bib` ready for Overleaf
- [ ] `discussion_QA.md` ready
- [ ] Novelty decision made (proposal written or explicitly dropped)
