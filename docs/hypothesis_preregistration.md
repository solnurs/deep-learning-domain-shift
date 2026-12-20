# Hypothesis Pre-registration

**Project:** DSSC5113 Final Project — Option A: *Can You Trust Your Model Outside the Lab?*
**Document version:** 1.1 (Stage 4A; compute-budget amendment 2026-12-20)
**Date:** 2026-12-20
**Status:** Pre-registered **before any model training** and before any model metric was computed on the validation or phone test set; amended **before any model result was reported** (see Amendment log).

**State of the project at pre-registration**

- **Data:** 1,146 public web images (10 fruit/vegetable classes) from Open Images V7 (585) and Wikimedia Commons (561).
- **Frozen split:** `data/manifests/train.csv` (917 images) and `data/manifests/val.csv` (229 images), group-aware `StratifiedGroupKFold` (seed 42, validation fold 0), committed in `2507a67`; split summary in `data/manifests/split_info.json`.
- **Frozen phone test set:** `data/test_phone/`, 200 photographs (10 classes × 20 images), lock commit `8a4e26329ac746583fa85641ecec1643b6148b10`, tag `test-set-lock`.
- **Frozen preprocessing:** `src/data.py` — aspect-preserving letterbox to 224×224, ImageNet normalisation; training augmentation (horizontal flip, ±15° rotation, mild colour jitter) on training images only; deterministic transform for validation and test.
- **No results exist yet.** No model has been trained, no validation or test metric has been computed, and no architecture detail or training hyperparameter is fixed by this document. They will be frozen in a public configuration before the first training run and will not depend on the test set.

**Purpose.** This document fixes, before training, the four hypotheses, their estimands, metrics, resampling procedures, decision rules and reporting policy. Pre-registration prevents hypotheses from being changed after seeing results (HARKing) and makes clear which analyses are confirmatory and which are descriptive.

**Amendment policy.** Any change to this document after the timestamp above must be recorded in an amendment log with date, reason, the affected section, and whether test results had been seen. Analyses changed after test results are seen are reported as exploratory, not confirmatory. **Amendment log:** see below (version 1.1).

**Amendment log**

- **2026-12-20 — Training compute budget reduced (before any model result was reported).** Because of a hard remaining-time constraint (about 4 hours for six training runs in the Google Colab GPU environment), the fixed training epoch budget was reduced from 30 epochs (E0 ScratchCNN) / 12 epochs (E1 ResNet-18) to **5 epochs for both models**, and the `CosineAnnealingLR` horizon `T_max` was set to match the new budget (**5** for both models; scheduler type, `eta_min` and all other training parameters are unchanged: AdamW, learning rates 1e-3 / 1e-4, weight decay 1e-4, batch size 32, CrossEntropyLoss, seeds 0/1/2, no early stopping). Research question, hypotheses H1–H4, estimands, metrics, bootstrap plan, decision rules, model selection rule, data, split, preprocessing, architectures and the single final test evaluation are unchanged. At the time of this amendment, one epoch of a preliminary old-budget run (ScratchCNN seed 0) had completed; no validation or test metric was reported or used for any decision. Old-configuration run artifacts are archived (not mixed with new checkpoints), and all runs restart from epoch 1 under the amended configuration, which has a distinct configuration hash. The amended training configuration is recorded in `src/train.py` (`TRAINING_CONFIGS`).

---

## 1. Research question

> "How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?"

The question is fixed and is not reworded. It is operationalised for a 10-class fruit and vegetable classifier:

- **Classes (fixed IDs 0–9):** apple, banana, bell_pepper, carrot, cucumber, lemon, onion, orange, potato, tomato.
- **Models (fixed scope):** E0 = Scratch CNN (trained from random initialisation); E1 = fine-tuned pretrained ResNet-18 (ImageNet initialisation, 10-class head). No other models; CLIP is excluded from the project.
- **Seeds:** 0, 1, 2 for each model (6 main runs).
- **Primary metric:** macro-F1.

---

## 2. Research objectives

1. **Quantify the domain drop:** estimate the loss in macro-F1 when moving from web images (in-distribution validation split) to real phone photographs (frozen test set) for both models, with a 95% confidence interval (**H1**).
2. **Compare the models:** estimate the phone-test macro-F1 advantage of E1 over E0 on the same phone photographs, with a paired-bootstrap 95% confidence interval, across three seeds (**H2**).
3. **Calibration:** fit a temperature on validation data only, verify that it reduces validation NLL without changing predicted labels/accuracy, and report whether the calibration effect transfers to the phone test set — where it may improve, be neutral, or worsen (**H3**).
4. **Selective prediction:** test whether abstaining on low-confidence predictions, using a rule chosen on validation data only, improves selective accuracy relative to full-coverage accuracy on the phone test set; a negative result is an acceptable outcome (**H4**).
5. **Reproducibility:** derive every reported number from saved predictions, with a single guarded final test evaluation after all choices are frozen.

---

## 3. Experimental scope

| Item | Fixed scope |
|---|---|
| Task | 10-class fruit/vegetable image classification |
| Training pool | 1,146 images (Open Images V7 585; Wikimedia Commons 561); raw files gitignored |
| Train / validation split | 917 / 229 images; group-aware `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, target `class_name`, groups `group_id`; validation fold 0; frozen in `2507a67` |
| Phone test set | 200 photographs, 10 classes × 20; 5 specimens per class × 4 lighting conditions; frozen and read-only |
| Models | E0 Scratch CNN; E1 fine-tuned ResNet-18; nothing else |
| Seeds | 0, 1, 2 for both models |
| Preprocessing | frozen in `src/data.py`: letterbox 224×224 + ImageNet normalisation (both models); train-only augmentation; deterministic eval transform |
| Primary metric | macro-F1 (10 fixed classes) |
| Test-set use | exactly one guarded evaluation, after all model, temperature and threshold decisions are frozen |
| Not in scope | dataset expansion, class changes, additional models, CLIP, modifications to the frozen test set |

**Scope of this document.** No architectures, optimisers, learning rates, batch sizes, epoch counts or schedules are fixed here. They belong to the training stage (Stage 4B) and must be recorded in public configuration before the first training run; the same split, preprocessing, evaluation code and metrics apply to both models. Any model-specific choice is made on validation data only.

**Test-set design facts relevant to inference.** The test set has a balanced 20 images per class; each class has 5 physical specimens and each specimen is photographed under 4 lighting conditions (daylight, dim, flash, lamp). Background and camera angle are coupled to lighting by design (black ↔ 45deg, white ↔ close, wood ↔ side, tabletop ↔ top). Consequently test photographs are not independent observations: the 4 photographs of one specimen are correlated, and single-factor attribution of errors is not possible.

---

## 4. H1 — Domain shift

### Hypothesis
**H1.** For both models E0 and E1, the macro-F1 on the phone test set is lower than the macro-F1 on the in-distribution validation split:

$$D = \text{MacroF1}_{\text{validation}} - \text{MacroF1}_{\text{phone}} > 0.$$

### Estimand and estimator
For model $m \in \{E0, E1\}$ and seed $s \in \{0,1,2\}$, with the checkpoint selected on validation (Section 11):

$$D_{m,s} = \text{MacroF1}_{\text{val}}(m,s) - \text{MacroF1}_{\text{phone}}(m,s).$$

The primary estimand for each model is the seed-averaged domain drop

$$\bar{D}_m = \frac{1}{3}\sum_{s=0}^{2} D_{m,s}.$$

Validation macro-F1 is computed on all 229 validation images; phone macro-F1 on all 200 test photographs. Validation and test predictions come from the same frozen checkpoint of run $(m,s)$.

### Metric
Macro-F1 (Section 8.1).

### Confidence interval
Two-sided 95% **percentile bootstrap interval** from an **independent bootstrap** (Section 10), as required by the assignment. In each of 10,000 iterations:

1. Resample validation indices ($n_{\text{val}}=229$) with replacement.
2. **Independently** resample phone test indices ($n_{\text{test}}=200$) with replacement.
3. Recompute validation and phone macro-F1 for each seed on its resampled set, form the three drops, and average them: $\bar{D}_m^{(b)}$.
4. Take the 2.5th and 97.5th percentiles of $\{\bar{D}_m^{(b)}\}_{b=1}^{10000}$.

The resampling is **not paired**: validation and phone test are different samples drawn from different distributions and have different sizes (229 vs 200), so no photo-level pairing exists.

### Decision rule
- **Supported** for model $m$ if $\bar{D}_m > 0$ **and** the lower bound of the 95% CI is $> 0$.
- **Contrary evidence** if the upper bound of the 95% CI is $< 0$.
- **Inconclusive** if the 95% CI includes 0.
- **H1 as a whole** is *fully supported* if supported for both E0 and E1, *partially supported* if supported for exactly one model, and *not supported* otherwise. Partial and contrary results are reported explicitly.
- **Statistical vs practical significance:** no binary "practically important" threshold is pre-registered. The full point estimate and CI are reported; statements about "how much is lost" rely on the magnitude of $\bar{D}_m$ and its CI, not on CI exclusion of zero alone.

### Secondary and sensitivity analyses (pre-specified, not used for the primary decision)
1. Per-seed $D_{m,s}$ with its own independent-bootstrap 95% CI; mean ± SD and min–max across seeds.
2. **Selection-optimism sensitivity:** domain drop computed with the **last-epoch** checkpoint's validation macro-F1 instead of the best-validation checkpoint (same bootstrap). This indicates how much of the validation score, and therefore of the drop, is attributable to selecting the best epoch on validation.
3. **Specimen-cluster sensitivity** for the phone component (Section 10.5): resample specimen clusters instead of photographs.

### Confounders and limitations
- **Validation selection optimism:** the checkpoint is chosen to maximise validation macro-F1, so the validation metric is optimistically biased; the domain drop may be overestimated. Sensitivity analysis 2 quantifies the size of this effect.
- **Multi-factor shift:** validation and phone test differ in domain (web vs phone), framing (Open Images views are 4%-margin crops; Commons views are full originals; phone photos are full kitchen scenes), lighting, background, camera angle and device/colour processing. The drop measures the total shift, not the causal effect of one factor; background and angle are coupled in the test design.
- **Composition differences:** validation is not perfectly balanced (19–32 images per class; source-mix deviations for mixed-source classes, e.g. bell_pepper 63.2% vs 52.8% Open Images), whereas the test set is balanced 20 per class. Macro-F1 gives equal weight to classes, but finite-support differences remain.
- **Dependence:** the 200 phone photos are clustered within 50 specimens; the photo-level bootstrap (required by the assignment) treats them as independent and likely gives intervals that are too narrow. Sensitivity analysis 3 addresses this.
- **Small samples:** 229 and 200 images; bootstrap percentile intervals are approximate.

### Inconclusive outcome
The 95% CI of $\bar{D}_m$ includes 0; or seeds point in conflicting directions. Inconclusive results are reported as inconclusive and not as "a trend".

---

## 5. H2 — Model comparison

### Hypothesis
**H2.** On the same phone test photographs, the fine-tuned ResNet-18 (E1) achieves a higher macro-F1 than the Scratch CNN (E0):

$$\Delta = \text{MacroF1}_{\text{phone}}(E1) - \text{MacroF1}_{\text{phone}}(E0) > 0.$$

The hypothesis is not assumed to be true; E1 may be worse, equal, or better.

### Estimand and estimator
For each seed $s$, using the seed-matched checkpoints of both models on the same 200 phone photographs:

$$\Delta_s = \text{MacroF1}_{\text{phone}}(E1,s) - \text{MacroF1}_{\text{phone}}(E0,s), \qquad \bar{\Delta} = \frac{1}{3}\sum_{s=0}^{2}\Delta_s.$$

The primary estimand is the seed-averaged paired difference $\bar{\Delta}$.

### Metric
Macro-F1 (Section 8.1) on the phone test set.

### Confidence interval
Two-sided 95% percentile **paired bootstrap** interval (Section 10), as required by the assignment. In each of 10,000 iterations:

1. Resample 200 phone-test photo indices with replacement.
2. Use **the same resampled indices** for E1 and E0 under all three seeds.
3. Compute macro-F1 for each of the six model-seed predictions on the resampled set and form $\bar{\Delta}^{(b)} = \frac{1}{3}\sum_s [\text{MacroF1}^{(b)}(E1,s) - \text{MacroF1}^{(b)}(E0,s)]$.
4. Take the 2.5th and 97.5th percentiles of $\{\bar{\Delta}^{(b)}\}$.

Pairing is valid because both models are evaluated on the same photographs; per-photograph difficulty is shared and cancels in the paired difference, reducing variance. Reusing the same indices across seeds keeps the three seed differences comparable within an iteration.

### Primary statistical verdict (decision rule)
The primary verdict for H2 is determined **solely** by the pre-registered seed-averaged paired-bootstrap rule:
- **Supported** if $\bar{\Delta} > 0$ and the lower bound of the 95% CI is $> 0$.
- **Contrary evidence** if the upper bound of the 95% CI is $< 0$.
- **Inconclusive** if the 95% CI includes 0.

As for H1, practical relevance is discussed from the effect-size CI, not from statistical significance alone. This primary verdict is not modified by the secondary seed-heterogeneity analysis below.

### Seed-heterogeneity analysis (secondary, descriptive)
Seed heterogeneity is analysed and reported separately from the primary verdict:
1. Per-seed $\Delta_s$ with per-seed paired-bootstrap 95% CI; mean ± SD and min–max across seeds; number of seeds with $\Delta_s > 0$ and number whose per-seed CI lower bound exceeds 0.
2. Sign agreement across seeds: whether all three seeds point in the same direction ($\Delta_s > 0$ for all $s$ or $\Delta_s < 0$ for all $s$) or seeds disagree in direction.
3. If seed directions conflict, this heterogeneity is explicitly stated in the interpretation and qualifies the strength/generalisation of the conclusion (the result is not described as consistent across seeds). It does **not** change the pre-registered primary decision rule: a supported primary verdict remains reported as supported (with the heterogeneity noted), an inconclusive verdict is not promoted to supported by a favourable majority of seeds, and no seed is dropped or reweighted. Likewise, a contrary primary verdict is not softened by a favourable seed.

### Other secondary and sensitivity analyses
1. Paired-bootstrap CI for the accuracy difference (E1 − E0) and per-class F1 differences (descriptive).
2. Specimen-cluster paired bootstrap sensitivity (Section 10.5).

### Confounders and limitations
- **System-level comparison:** E1 differs from E0 in architecture (residual connections), initialisation (ImageNet-pretrained weights) and optimisation behaviour. The comparison estimates the performance difference between the two required model configurations, not the isolated causal effect of pretraining or of residual connections.
- **Protocol fairness:** both models use the frozen split, the same preprocessing/augmentation pipeline and the same evaluation; training hyperparameters are fixed in public configuration before training and are not tuned on test. Some asymmetry is inherent (a pretrained network typically converges faster); this is part of the compared configurations.
- **CI interpretation:** the photo-level bootstrap captures uncertainty from the finite 200-photo test sample only. It does **not** include training-seed variability; with three seeds, the seed spread is a crude estimate of training variability and is reported separately. A narrow paired-bootstrap CI must not be read as "robust to seeds".
- **Dependence and small sample:** photographs within a specimen are correlated; the specimen-cluster sensitivity analysis (Other secondary and sensitivity analyses, item 2) addresses this; 20 images per class limits per-class precision.

### Inconclusive outcome
The 95% CI of $\bar{\Delta}$ includes 0 (the primary decision rule). Seed-direction disagreement alone is reported through the separate heterogeneity analysis and does not by itself change an otherwise supported or contrary primary verdict.

---

## 6. H3 — Calibration (temperature scaling)

### Hypothesis
**H3.** Temperature scaling fitted on validation data only reduces validation negative log-likelihood (NLL) relative to uncalibrated predictions, without changing predicted labels or accuracy. Its effect on phone-test calibration is reported without a directional promise: under domain shift calibration may improve, be neutral, or worsen.

**Methodological note (stated before results).** Because the temperature $T$ is chosen to minimise validation NLL, a decrease in validation NLL is expected *by construction* whenever the uncalibrated model is miscalibrated. H3a is therefore a **fit-consistency check**, not evidence of generalisation. The informative questions are: (i) does validation ECE also improve (it is not the fitting objective); and (ii) does the validation-fitted temperature help, do nothing, or hurt on the phone test set (H3b). No improvement on the phone test set is promised.

### Procedure (fixed)
1. For each model $m$ and seed $s$, take the logits $z$ on the 229 validation images from the selected checkpoint.
2. Define the tempered distribution $p_T(y \mid x) = \operatorname{softmax}(z / T)$ with a single scalar $T > 0$ per (model, seed).
3. Fit $T$ by minimising the mean validation NLL
   $$\mathcal{L}(T) = -\frac{1}{n_{\text{val}}} \sum_{i=1}^{n_{\text{val}}} \log p_T(y_i \mid x_i).$$
   Optimisation: bounded scalar minimisation on $\log T \in [\log 0.05, \log 50]$, tolerance $10^{-8}$, starting from $T = 1$; the optimum is verified against a dense grid (10,000 log-spaced values in $[0.01, 100]$) so the reported optimum is not an optimiser artefact. $T^*$ is saved in `results/decisions.json` and is **never refitted on phone test data**.
4. Apply $T^*$ unchanged to the phone-test logits.
5. Metrics: NLL (natural logarithm), ECE with 15 equal-width bins on $[0,1]$ (primary), multiclass Brier score, reliability diagram (15 bins), and accuracy. Secondary ECE with 10 and 20 bins for bin sensitivity.
6. **Invariant check:** for any $T > 0$, $\arg\max_c \operatorname{softmax}(z/T)_c = \arg\max_c z_c$, so predicted labels and accuracy must be identical before and after scaling. This is verified programmatically; accuracy change is exactly zero by construction and is not an empirical finding.

### Interpretation of the H3a bootstrap CI (conditional analysis)
$T^*$ is fitted on the same 229 validation images that are then used to compute $\text{NLL}_{\text{before}}$ and $\text{NLL}_{\text{after}}$ and to resample in the paired bootstrap. The bootstrap holds $T^*$ **fixed at its validation-fitted value**, so the resulting interval captures only the sampling variability of the NLL difference on validation for that fixed fitted temperature, treating $T^*$ as if it had been pre-specified. It does **not** propagate the uncertainty of the temperature-fitting process (e.g. how much $T^*$ would vary under a different validation sample), and it is **not** an independent or unbiased estimate of generalisation/out-of-sample performance. H3a is therefore a **conditional fit-consistency analysis**: it asks whether the fitted $T^*$ lowers NLL relative to $T = 1$ on the same data, conditional on $T^*$. The out-of-sample question is addressed only by H3b on the untouched phone test set, where $T^*$ is fixed in advance relative to test data.

### Success criteria and decision rules
- **H3a (validation fit):** the fit-consistency check passes if $T^*$ is finite and inside the search bounds, $|\log T^*|$ is not within numerical tolerance of 0 (i.e. $T^*$ is not indistinguishable from 1), and the **conditional** paired-bootstrap 95% CI (resampling validation images, same indices before/after, with $T^*$ held fixed at its validation-fitted value) for $\text{NLL}_{\text{after}} - \text{NLL}_{\text{before}}$ lies entirely below 0. If $T^* \approx 1$ (e.g. $|T^* - 1| \le 0.01$ or NLL improvement $< 10^{-4}$ nats), the result is stated as "no evidence of miscalibration on validation". This check is conditional on the fitted $T^*$ and is not a generalisation confidence interval (see the paragraph above).
- **Validation ECE (secondary):** ECE before vs after with the same conditional paired-bootstrap 95% CI on validation (holding $T^*$ fixed); classified as improved (CI upper $< 0$), worsened (CI lower $> 0$) or no detectable change (CI includes 0). ECE improvement is not guaranteed by NLL fitting; the same conditional-interpretation caveat applies.
- **H3b (phone-test transfer, two-sided, no directional hypothesis):** for each model and seed, apply the frozen $T^*$ (not fitted on test); report NLL, ECE (15 bins), Brier and accuracy before and after with paired-bootstrap 95% CIs for the difference (after − before). Because $T^*$ is fixed before seeing test data, this interval reflects phone-test sampling variability conditional on the fixed validation-fitted $T^*$; it does not include validation-fitting uncertainty for $T^*$.
  - classified **improved** if the CI upper bound $< 0$;
  - **worsened** if the CI lower bound $> 0$;
  - **no detectable change** if the CI includes 0.
  Results are reported per seed and as mean ± SD across seeds; no improvement under shift is claimed or assumed.
- H3 as a whole: H3a is judged by the consistency check above; H3b is reported descriptively and is not reduced to a pass/fail verdict.

### Confounders and limitations
- **Shared validation use:** $T$ is fitted on the same validation split used for checkpoint selection, which may slightly bias both the validation calibration estimate and $T^*$; fitting is per seed and reported.
- **Global scalar temperature:** a single $T$ cannot correct class-conditional or input-dependent miscalibration. It preserves predicted labels but can change the ordering of confidence scores across samples (relevant to H4).
- **ECE limitations:** ECE is sample-size dependent (validation 229, test 200) and bin-dependent; with 20 images per class test bins are noisy. It is not a proper scoring rule, so NLL and Brier are reported alongside. Reliability diagrams are visual summaries; bootstrap CIs are approximate.
- **Shift:** calibration fitted on web images may not transfer to phone photographs; label ambiguity/noise in either set affects calibration estimates.

### Inconclusive outcome
Validation NLL conditional CI includes 0 or $T^* \approx 1$ (no evidence of miscalibration); phone-test difference CI includes 0 for NLL/ECE (no detectable transfer effect, not evidence that calibration "works").

---

## 7. H4 — Selective prediction

### Hypothesis
**H4.** Confidence-based abstention using a threshold chosen on validation data only improves selective accuracy relative to full-coverage accuracy on the phone test set. The hypothesis may fail under domain shift; a null or negative result is an acceptable, reportable result.

### Confidence score
- **Primary:** $s(x) = \max_c p(y = c \mid x)$ — the maximum softmax probability of the uncalibrated model ($T = 1$) of the selected checkpoint for each (model, seed). This is the model's own stated confidence.
- **Secondary sensitivity:** temperature-scaled confidence $s_T(x) = \max_c \operatorname{softmax}(z/T^*)_c$ using the validation-fitted $T^*$ from H3, with the same threshold rule. Reported separately; note that scaling can change the ordering of confidence across samples even though it never changes the argmax label.

### Threshold rule (fixed in advance, validation-only)
The **algorithm** is the same for every model and seed; the **numerical threshold value $\tau$ is estimated separately** for each (model, seed) from that run's 229 validation confidence scores and is not shared across models or seeds. For each (model, seed) independently:

1. Compute $s(x)$ on all 229 validation images.
2. Set $\tau$ = the 20th percentile of the validation scores (`numpy.percentile(scores, 20, method="linear")`), i.e. a **target validation coverage of 80%** (the 20% least-confident validation images would be abstained).
3. Apply the run's $\tau$ unchanged to the phone test: accept the prediction if $s(x) \ge \tau$, otherwise abstain. Ties at $\tau$ are accepted (conservative). Actual validation coverage is recorded (ties may raise it slightly above 80%).

**Justification of the threshold rule.** 80% coverage is fixed a priori as a conventional operating point that (i) retains a large majority of photographs (≈160 of 200 expected if the confidence distribution matched), enough for a meaningful selective-accuracy estimate; (ii) abstains on the least-confident fifth without choosing a threshold from observed accuracy, which would depend on unseen performance; (iii) applies the same threshold-selection algorithm to every model and seed, while the numerical value $\tau$ is computed separately for each (model, seed) from that run's validation scores — the rule is model-agnostic, but the threshold is run-specific and not a single shared constant; and (iv) is complemented by the full risk–coverage curve, so conclusions do not hinge on one operating point. No threshold is tuned on the phone test set; the threshold is not revised after seeing test results.

### Metrics
With accepted set $A_\tau = \{i : s(x_i) \ge \tau\}$:

- **Coverage** $= |A_\tau| / N$.
- **Selective accuracy** $= \frac{1}{|A_\tau|}\sum_{i \in A_\tau} \mathbf{1}[\hat{y}_i = y_i]$.
- **Selective risk** $= 1 - \text{selective accuracy}$.
- **Full-coverage accuracy** $= \frac{1}{N}\sum_{i=1}^{N} \mathbf{1}[\hat{y}_i = y_i]$.
- **Selective gain** $\Delta_{\text{SA}} = \text{selective accuracy}(\tau) - \text{full-coverage accuracy}$ on the same test set.
- **Risk–coverage curve** (selective risk vs coverage over all thresholds) and **AURC** $= \frac{1}{N}\sum_{k=1}^{N} \text{risk}@\text{coverage}(k/N)$ as secondary summaries; selective macro-F1 and per-class accepted counts as secondary metrics.

### Confidence interval and decision rule

**Bootstrap statistic.** Paired bootstrap over the 200 phone photographs (10,000 iterations): resample test indices with replacement; the threshold $\tau$ of each (model, seed) is held fixed at its validation value. For iteration $b$ and run $(m,s)$, with accepted set $A^{(b)}_{m,s} = \{i \in S^{(b)} : s_{m,s}(x_i) \ge \tau_{m,s}\}$:

- if $|A^{(b)}_{m,s}| > 0$: $\text{SA}^{(b)}_{m,s} = \frac{1}{|A^{(b)}_{m,s}|}\sum_{i \in A^{(b)}_{m,s}} \mathbf{1}[\hat{y}_i = y_i]$;
- if $|A^{(b)}_{m,s}| = 0$: $\text{SA}^{(b)}_{m,s} := 0$ (fixed **boundary convention**: a system that accepts no photographs has zero correct accepted predictions; this is the conservative endpoint of the $[0,1]$ range and never favours H4).

Then $\Delta^{(b)}_{m,s} = \text{SA}^{(b)}_{m,s} - \text{FA}^{(b)}_{m,s}$ (full-coverage accuracy on the same resample) and the seed-averaged replicate is $\bar{\Delta}^{(b)}_{\text{SA},m} = \frac{1}{3}\sum_s \Delta^{(b)}_{m,s}$. **No bootstrap iteration is dropped**: dropping iterations with zero accepted predictions would condition on the event $|A|>0$, which depends on the resampled confidence distribution, and would bias the interval. The primary estimand $\Delta_{\text{SA}}$ on the actual test set is unchanged. The 95% CI is the 2.5th and 97.5th percentiles of $\{\bar{\Delta}^{(b)}_{\text{SA},m}\}_{b=1}^{10000}$.

**Zero-accepted diagnostics and degeneracy rule.** For each (model, seed), record the observed test coverage $k_{m,s}/200$ and the number $B_0$ of the 10,000 iterations with $|A^{(b)}_{m,s}| = 0$ (and, for the seed-averaged statistic, the number of iterations where at least one seed has $|A^{(b)}_{m,s}| = 0$). Under ≈80% coverage the event has probability ≈$(0.2)^{200}$ and $B_0 = 0$; it can become non-negligible only if the threshold transfers poorly and coverage collapses under shift (e.g. about 1.8% of iterations at 2% test coverage, about 13% at 1% coverage). If $B_0 \ge 1\%$ of iterations (≥100 of 10,000) for any seed entering the seed-averaged statistic, or if the observed test coverage is 0 for that model-seed, the bootstrap distribution is **boundary-dominated**: the interval then depends materially on the arbitrary boundary convention and is not used for a supported/contrary verdict. In that case H4 for that model is reported as **not estimable / inconclusive at $\tau$** (cause: degenerate coverage), the observed coverage and $B_0$ are reported, and the conclusion rests on the risk–coverage curve (the estimand is undefined on the actual data if $k=0$). Below this trigger, the boundary convention affects at most a negligible fraction of replicates and the percentile CI is reported with $B_0$ recorded.

- **Supported** for a model if the seed-averaged $\Delta_{\text{SA}} > 0$ and the lower bound of the 95% CI is $> 0$.
- **Contrary evidence** if the upper bound of the 95% CI is $< 0$ (abstention reduces selective accuracy).
- **Inconclusive** if the 95% CI includes 0.
- **Not estimable / inconclusive at $\tau$** if the degeneracy rule triggers (boundary-dominated bootstrap: $B_0 \ge 1\%$ for any seed, or observed test coverage 0).
- **Coverage is always reported.** Actual test coverage may differ from 80% under shift; a gain in selective accuracy obtained only by a large drop in coverage is reported and discussed, not presented as an unambiguous success. Per-seed $\Delta_{\text{SA}}$, per-seed CI, $B_0$ and test coverage are reported.

### Confounders and limitations
- **Threshold transfer:** a threshold from in-distribution validation may not match the confidence distribution on phone photos; coverage may fall or rise; this is reported as a result.
- **Selection of the accepted subset:** the accepted subset is selected by model confidence; the comparison with full-coverage accuracy is valid on the same test set with a fixed threshold, but the bootstrap accounts only for photo sampling, not for model-selection uncertainty.
- **Max-softmax reliability:** if calibration fails under shift (H3b), max-softmax may not rank errors well and H4 may fail; a negative result is acceptable and planned for.
- **Threshold estimation noise:** 229 validation images make the 20th percentile imprecise; the full risk–coverage curve and the temperature-scaled secondary sensitivity show robustness.
- **Dependence and small sample:** photographs within a specimen are correlated; cluster-bootstrap sensitivity is reported for $\Delta_{\text{SA}}$ as a secondary check.

### Inconclusive outcome
The 95% CI of $\Delta_{\text{SA}}$ includes 0; or selective accuracy improves only with a substantial coverage loss (reported, not claimed as success); or the degeneracy rule triggers (boundary-dominated bootstrap with $B_0 \ge 1\%$ for any seed, or observed test coverage 0), in which case H4 is reported as not estimable / inconclusive at $\tau$.

---

## 8. Primary and secondary metrics

All metrics are computed from saved logits/probabilities and labels; `predictions/` is the single source of truth for every reported number. Predictions are hard class labels $\hat{y} = \arg\max_c z_c$ (ties broken toward the lowest class ID). Probabilities are softmax outputs; metrics use float64 arithmetic on saved float32 logits.

### 8.1 Primary metric — Macro-F1
For the fixed label set $\mathcal{C} = \{0, \dots, 9\}$, with $TP_c, FP_c, FN_c$ the one-vs-rest counts for class $c$:

$$F1_c = \frac{2\,TP_c}{2\,TP_c + FP_c + FN_c}, \qquad \text{MacroF1} = \frac{1}{10}\sum_{c=0}^{9} F1_c,$$

with $F1_c = 0$ when the denominator is zero (`zero_division=0`). Macro-F1 gives every class equal weight regardless of support; this is the main metric required by the assignment and is used for H1, H2 and model selection.

### 8.2 Secondary metrics
- **Accuracy** = fraction of correct predictions.
- **Per-class precision, recall, F1**; **macro precision / recall**.
- **Confusion matrices:** raw counts and row-normalised.
- **NLL** $= -\frac{1}{N}\sum_i \log p(y_i \mid x_i)$ (natural log); before and after temperature scaling.
- **ECE** $= \sum_{b=1}^{B} \frac{n_b}{N} \lvert \text{acc}_b - \text{conf}_b \rvert$ with $B = 15$ equal-width bins on $[0,1]$; $\text{conf}_b$ = mean top-class probability in bin, $\text{acc}_b$ = fraction correct in bin; empty bins contribute 0. Secondary $B \in \{10, 20\}$ for sensitivity. Reliability diagram plotted with 15 bins.
- **Multiclass Brier score** $= \frac{1}{N}\sum_i \sum_{c=0}^{9} (p_{ic} - \mathbf{1}[y_i = c])^2$.
- **Selective prediction:** coverage, selective accuracy, selective risk, risk–coverage curve, AURC, selective macro-F1.
- **Domain drop** $\bar{D}_m$ and **paired model difference** $\bar{\Delta}$.
- **Temperature** $T^*$ per model and seed.

### 8.3 Statistical vs practical significance
Confidence intervals quantify sampling uncertainty; they are not a binary verdict on practical importance. No smallest-effect threshold is pre-registered. Results are reported as point estimate + 95% CI, and practical interpretation discusses the magnitude of the effect relative to the baseline and the CI width. "CI excludes 0" is described as statistical evidence, not automatically as a large or important effect.

---

## 9. Statistical analysis plan

### 9.1 Confirmatory structure
Four pre-registered hypotheses with distinct estimands are evaluated:

| Hypothesis | Estimand | Primary metric | Resampling | 95% CI | Supported if |
|---|---|---|---|---|---|
| H1 (both models) | $\bar{D}_m$: seed-averaged validation − phone macro-F1 | Macro-F1 | Independent bootstrap over validation (229) and phone (200); 10,000 iters | Percentile | $\bar{D}_m > 0$ and CI lower $> 0$ |
| H2 | $\bar{\Delta}$: seed-averaged phone macro-F1(E1) − macro-F1(E0) | Macro-F1 | Paired bootstrap over 200 phone photos, same indices for both models and all seeds; 10,000 iters | Percentile | $\bar{\Delta} > 0$ and CI lower $> 0$ |
| H3a | Validation NLL after − before temperature scaling | NLL | Paired bootstrap over 229 validation images, $T^*$ held fixed (conditional); 10,000 iters | Percentile, conditional fit-consistency (not a generalisation CI) | CI upper $< 0$ and $T^*$ not ≈ 1 |
| H3b | Phone-test NLL / ECE / Brier after − before (frozen $T^*$) | NLL, ECE, Brier | Paired bootstrap over 200 phone photos | Percentile | Descriptive: improved / no detectable change / worsened |
| H4 | $\Delta_{\text{SA}}$: seed-averaged selective accuracy(τ) − full-coverage accuracy | Accuracy | Paired bootstrap over 200 phone photos, τ frozen; 10,000 iters; boundary convention and degeneracy rule in Section 7 | Percentile | $\Delta_{\text{SA}} > 0$ and CI lower $> 0$ (unless degeneracy rule triggers → not estimable/inconclusive) |

### 9.2 Seed handling
- Every main metric is reported **per seed** and as **mean ± SD** across seeds 0, 1, 2 (assignment requirement).
- The primary CI is computed from the **seed-averaged** estimand inside each bootstrap iteration, with the same resampled photo indices used for all seeds. This CI represents uncertainty due to the finite validation/test sets for the three trained runs; it does **not** cover training-seed variability, which is reported separately as seed SD and min–max.
- Seed-averaged quantities are unweighted means of the three per-seed metrics.
- For H2, the primary verdict from the seed-averaged paired-bootstrap CI is reported separately from the secondary seed-heterogeneity analysis (Section 5); direction disagreement across seeds is stated explicitly in the interpretation but does not override or change the pre-registered primary decision rule.

### 9.3 Multiplicity and reporting discipline
- The four hypotheses are pre-specified and evaluated on separate estimands; 95% CIs are marginal and no multiplicity correction is pre-registered. All outcomes, including contrary and inconclusive ones, are reported.
- No p-values are used for decisions; decisions use the pre-registered CI rules. No optional stopping: the test set is evaluated once.
- Secondary/sensitivity analyses are labelled as such and are not used to declare a hypothesis supported.
- All analyses are deterministic given saved predictions and the fixed bootstrap seed (Section 10.2).

### 9.4 Single final test evaluation
All models, checkpoints, temperatures and thresholds are frozen and saved (`results/decisions.json`) before the single guarded test evaluation in the evaluation notebook. That block runs once, saves test predictions/logits/probabilities to `predictions/`, and all later tables/figures read the saved files. If the evaluation block fails, the cause is fixed and documented; the test set is not modified and no tuning is performed.

---

## 10. Bootstrap methodology

### 10.1 Why bootstrap for macro-F1
Macro-F1 is a non-linear, non-decomposable function of the confusion matrix (an unweighted mean of per-class ratios), so a simple closed-form confidence interval is not available and normal-approximation intervals are unreliable. The non-parametric bootstrap estimates the sampling distribution of the metric by resampling observations with replacement. All procedures use **$B = 10{,}000$ iterations** and the **percentile method**: the 95% CI is the 2.5th and 97.5th percentiles of the bootstrap distribution (`numpy.percentile(..., [2.5, 97.5], method="linear")`). No bias correction or acceleration (BCa) is pre-registered; percentile intervals are approximate, especially for skewed statistics with small per-class counts, and this is acknowledged in interpretation.

### 10.2 Random seed and determinism
A fixed bootstrap RNG seed, **`BOOTSTRAP_SEED = 2026`** (`numpy.random.default_rng(2026)`), is used for every bootstrap procedure. Resample index matrices are drawn deterministically from this seed; paired comparisons reuse the same indices within an iteration. Combined with saved predictions, this makes every CI exactly reproducible. Monte Carlo error with 10,000 resamples is small but not zero; it is part of the approximation.

### 10.3 Paired and independent bootstrap
- **Paired bootstrap (H2, H4, calibration before/after):** the same resampled observation indices are used for both models, for all seeds, and/or for before vs after measurements. This is valid because predictions are paired on the same photographs; the per-photograph difficulty is shared and cancels in the difference, giving a narrower and correct interval for the difference.
- **Independent bootstrap (H1 domain drop only):** in each iteration the validation set (229) and the phone test set (200) are resampled **independently** with replacement, then the two macro-F1 values are computed and their difference is taken. This is required by the assignment and is statistically necessary: validation and phone test are different samples from different distributions (and different sizes), so pairing them would be meaningless. The two resamples are never linked.

### 10.4 Correctness for macro-F1
- **Fixed label set:** in every resample, macro-F1 is computed over all 10 fixed classes; the denominator of the macro average is always 10.
- **Absent class in a resample:** if a class has no support (or no predictions and no support) in a particular resample, its F1 is set to 0 (`zero_division=0`). With 20 images per class in the test set, the probability that a class is absent from a 200-draw resample is $(0.9)^{200} \approx 7 \times 10^{-10}$; in validation (minimum 19 images per class) it is also negligible. These events are therefore effectively impossible, but the convention is fixed and any occurrence is recorded.
- **Class balance in resamples:** bootstrap resamples are not stratified; class counts vary around the original proportions. Macro-F1 weights classes equally by definition, which matches the balanced 20-per-class test design and keeps the metric well defined on unbalanced resamples.
- **Seeds:** for seed-averaged estimands, per-seed metrics are recomputed on the same resample and then averaged, preserving the meaning of the seed mean.
- **Non-smoothness caveat:** the bootstrap distribution of a ratio-based statistic can be skewed; percentile intervals may be asymmetric and slightly off in the tails. With 20 per class the approximation is reasonable, and all decisions also report the point estimate and width.

### 10.5 Secondary sensitivity: specimen-cluster bootstrap
Because the 200 phone photographs come from 50 physical specimens (5 per class × 10 classes), photographs within a specimen are correlated and the photo-level bootstrap likely gives intervals that are too narrow. As a **secondary sensitivity analysis only** (the primary method remains the assignment-mandated photo-level bootstrap), key phone-test estimates (H1 phone component, H2 difference, H4 selective gain) are recomputed with a cluster bootstrap: in each iteration, 50 specimens are sampled with replacement from the 50 specimen clusters and all 4 photographs of each selected specimen are included; the same cluster indices are used for both models and all seeds in paired comparisons. The resulting intervals are reported next to the primary intervals to show the effect of within-specimen dependence; they are not used to change any primary decision.

---

## 11. Model selection policy

1. **Data discipline:** training uses only the 917 training images; the 229 validation images are used for model selection, temperature fitting and threshold selection; the 200 phone test images are used only in the single final evaluation. No test image or test label is used for any choice.
2. **Configurations frozen before training:** exact architectures and training hyperparameters (optimiser, learning rate, schedule, batch size, number of epochs, loss, frozen/unfrozen layers, weight decay) are fixed in public configuration before the first training run, for both models and all seeds. They are not tuned on the test set and are not invented in this document. Training uses only the frozen split, frozen preprocessing and frozen augmentation from `src/data.py`.
3. **Runs:** both models × seeds 0, 1, 2 = 6 main runs. Every run (including failed or interrupted runs) is recorded in `experiments/experiment_log.csv` with model, seed, configuration, library versions, hardware, status, best-epoch validation metrics, training time, checkpoint path and notes.
4. **Checkpoint selection:** for each run, validation macro-F1 is evaluated after every epoch. The selected checkpoint is the epoch with the **highest validation macro-F1**; ties are broken by lower validation NLL, then by the earlier epoch. This checkpoint is used for all validation-derived quantities (temperature, threshold, validation metrics) and for the final test predictions. No test signal is involved. (The resulting validation optimism is acknowledged in H1 and Section 14; the last-epoch validation metric is reported as a sensitivity check.)
5. **Validation predictions:** logits, probabilities and labels on the validation split are saved for every (model, seed) to `predictions/`; all validation-based analysis (H3a, threshold selection) reads those saved files.
6. **Freezing decisions:** fitted temperatures $T^*$, selective thresholds $\tau$, selected checkpoint identifiers and all configuration hashes are written to `results/decisions.json` before the final test evaluation.
7. **Final test evaluation:** a single guarded evaluation block applies the frozen models/preprocessing to the 200 phone photographs, computes test metrics once, and saves test logits/probabilities/predictions to `predictions/`. After it runs, no model is retrained, no temperature or threshold is refitted, and no model is reselected. All reported test numbers are derived from these saved predictions.

---

## 12. Leakage prevention

- **Frozen split before modelling:** the train/validation split was created before any model existed (group-aware, groups by `group_id`; zero group overlap; zero candidate-ID/path/SHA-256 overlap; zero cross-split pHash pairs ≤8; all checks recorded in `data/manifests/split_info.json`). It is not modified after this pre-registration.
- **Frozen, read-only test set:** `data/test_phone/` is locked (commit `8a4e263…`, tag `test-set-lock`; `SHA256SUMS` covers 200 images + manifest). The test set is never modified, renamed, relabelled or recompressed; it is not used for training or validation, and its labels are not used for model selection, calibration or threshold selection. Until the single final evaluation it is read only for integrity/leakage hashing.
- **Disjointness verified programmatically:** Stage 3 verified no overlap between train/validation and test images (no candidate ID, path, SHA-256 or pHash ≤8 match; minimum pHash distance to a test image is 11), and no exact/near duplicates across splits.
- **Consistent preprocessing:** both models use the same frozen deterministic evaluation transform; no augmentation is applied to validation or test images; raw files are untouched and no preprocessed copies are cached with labels.
- **Traceability:** every reported number is reproducible from saved predictions/logits; files are recorded with hashes in `results/decisions.json`; the experiment log records every run, including failures.
- **Single evaluation:** the test set is evaluated once, after all decisions are frozen. If an integrity check fails or an accidental test access occurs, the evaluation stops and the incident is recorded before any result is reported.

---

## 13. Negative-result reporting

- **Pre-commitment to report all outcomes:** every pre-registered hypothesis is reported with its point estimate, 95% CI and pre-registered decision, regardless of whether it is supported, contradicted or inconclusive. Inconclusive results are not reworded as positive trends; contrary results are reported as such.
- **No result fabrication or HARKing:** hypotheses, metrics and decision rules are fixed in this document before training. Any analysis added after seeing results is clearly labelled exploratory. No seeds, thresholds, bins or hypotheses are added or removed to obtain a desired outcome.
- **At least one real negative result:** the project must report at least one genuinely observed result that did not work, with an honest explanation. Planned sources of a real negative result (whichever actually occurs; nothing is assumed in advance) are: (i) H3b — the validation-fitted temperature worsens or fails to improve phone-test NLL/ECE; (ii) H4 — confidence-based abstention fails to improve selective accuracy or costs substantial coverage; (iii) H1 or H2 — the expected direction/CI is not met; (iv) any logged validation-only training or augmentation variant that underperforms the baseline, if actually run and recorded in the experiment log. The final report will state which real negative result(s) were observed; if all main hypotheses are supported, a negative result will be taken from actual logged experiments, never invented.
- **Honest calibration and selective reporting:** calibration and selective-prediction results are reported for both models and all seeds, including any worsening or coverage loss; no cherry-picking of bins, seeds or thresholds.
- **Experiment log:** every run, including failed or interrupted runs, is recorded in `experiments/experiment_log.csv` with status and notes.

---

## 14. Limitations

1. **Small data:** 1,146 training images (917/229 split) and a 200-photo test set (20 per class); validation per-class counts range from 19 to 32. CIs are wide and per-class claims are weak.
2. **Non-independent phone test set:** 10 classes × 5 specimens × 4 lighting conditions; photographs of one specimen are correlated, backgrounds and angles are coupled to lighting, and all photos come from one phone and one environment. The assignment-mandated photo-level bootstrap treats photos as independent and likely understates uncertainty; the specimen-cluster sensitivity analysis is reported alongside.
3. **Domain shift is multi-factor:** web vs phone, framing (Open Images 4%-margin crops vs full originals vs phone scenes), lighting, background, angle and device processing change together. The domain drop is a total effect, not an attribution to one factor.
4. **Source–class confounding:** apple, banana and tomato come only from Open Images; lemon and onion only from Wikimedia Commons; five classes mix sources with some validation source-mix deviations. Validation source mix cannot be balanced for single-source classes.
5. **Validation selection optimism:** the checkpoint is chosen by validation macro-F1 and the temperature and threshold are fitted on the same validation split, so validation metrics and the domain drop are optimistically biased; the last-epoch sensitivity analysis quantifies part of this.
6. **Few seeds:** three seeds (0, 1, 2) give a crude estimate of training variability; the primary CIs cover only validation/test sampling uncertainty, not seed variability.
7. **Bootstrap approximation:** percentile bootstrap intervals for macro-F1 and ECE are approximate (non-linear statistic, small per-class counts, ECE bin dependence, Monte Carlo error at 10,000 resamples); no BCa correction is used.
8. **Calibration limitations:** ECE is sample- and bin-dependent and not a proper scoring rule (NLL and Brier are reported with it); a single global temperature cannot correct class-conditional or input-dependent miscalibration and can change confidence ordering across samples; calibration fitted in-distribution may not transfer under shift; the H3a validation NLL bootstrap CI is conditional on the validation-fitted $T^*$ (it treats $T^*$ as fixed and does not include uncertainty from fitting) and is a fit-consistency check, not an independent generalisation interval.
9. **Selective-prediction limitations:** a validation-chosen threshold may not transfer to the phone confidence distribution; actual test coverage is reported; max-softmax confidence may be unreliable under shift; the accepted subset is chosen by the model itself; empty accepted sets in bootstrap resamples use the fixed conservative boundary convention ($\text{SA}=0$), and if such resamples are non-negligible ($B_0 \ge 1\%$) the interval is boundary-dominated and H4 is reported as not estimable/inconclusive at $\tau$ rather than used for a verdict.
10. **Model comparison is system-level:** E1 differs from E0 in architecture, pretrained initialisation and optimisation dynamics; the comparison follows the assignment's definition (fine-tuned pretrained model vs from-scratch baseline) but cannot isolate the effect of pretraining alone.
11. **Scope of pre-registration:** failure-gallery analysis, error-cause analysis and any additional validation experiments are separate required deliverables and are not part of the confirmatory hypotheses in this document; they are reported as exploratory with the same honesty rules.
12. **Generalisability:** results apply to this 10-class fruit/vegetable dataset, these two web sources and this phone-photo collection protocol only.

---

*End of pre-registration (version 1.1, 2026-12-20). Amendment log: see front matter.*
