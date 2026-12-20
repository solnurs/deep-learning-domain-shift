# Final Phone-Test Evaluation Report — Domain Shift, Calibration and Selective Prediction (Stage 13B)

**Date of evaluation:** 2026-12-21 (UTC 2026-12-20T21:32:44; one guarded execution)
**Protocol ID:** `final_experiment_freeze_v1.0_2026-12-21`
**Dataset version:** `train-693c32d1_val-4582ace7`
**Phone manifest SHA-256:** `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`
**Branch / HEAD at evaluation:** `main` / `ce1e1fda8498f72ddce20a230e6a18b81cb55576`
**Companion notebook:** [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](../notebooks/07_Final_Domain_Shift_Analysis.ipynb) (executed top-to-bottom, 0 errors)
**Verified outputs:** `predictions/*.csv`, `results/final_phone_evaluation/*` (`verification_report.json`: 55/55 PASS)

> **Single evaluation.** This is the one authorized, guarded evaluation on the frozen phone test set (200 photographs; 10 classes × 20; 50 specimens × 4). No model, temperature, threshold, preprocessing or prompt was changed before or after it. E2 CLIP was **not** evaluated on the phone test set.

---

## 1. Executive summary

- The 200-photo phone test set was evaluated once through the guarded pipeline; all 6 E0/E1 best checkpoints produced 200 predictions each (1,200 primary predictions, 8 prediction files including 2 differing last-epoch checkpoints). No image failed to decode; no sample was dropped or modified.
- **Severe domain shift:** phone Macro-F1 dropped from 0.627 to **0.065 ± 0.008** for ScratchCNN (domain drop **0.562**, 95% CI [0.494, 0.620]) and from 0.942 to **0.422 ± 0.029** for ResNet-18 (**0.520**, 95% CI [0.465, 0.583]). **H1: fully supported.**
- **Model comparison on phone:** E1 ResNet-18 exceeds E0 ScratchCNN by **0.357 Macro-F1** (95% CI [0.294, 0.412]; accuracy difference +0.377). **H2: supported** (all three seeds positive). E0 collapses close to chance (accuracy 0.117); E1 retains partial skill (accuracy 0.493) but fails strongly on some classes. H2 tests the phone-test performance difference between the models, not the difference between their domain drops; the observed drop difference (0.0423) was not separately tested.
- **Calibration transfer failed:** validation-fitted temperature scaling did not transfer to the phone domain. Applying the frozen temperatures (all T* < 1) **worsened** NLL, ECE15 and Brier across **all six runs** (H3b descriptive negative result); because all frozen temperatures were below 1, scaling sharpened the predictive distributions, which was detrimental under the observed phone-domain shift. No temperature was refitted on phone data.
- **Selective prediction:** selective prediction improves accuracy among accepted ResNet-18 predictions, but the frozen validation threshold transfers poorly in terms of coverage: only approximately 35.3% of phone images are accepted on average (29.5–42%), compared with the 80% target on validation. E1 selective gain is **+0.240** (95% CI [0.167, 0.314]; **H4 supported**); E0 is **inconclusive** (+0.028, 95% CI [−0.0075, 0.0653]; coverage 0.473).
- **Sensitivity analyses:** specimen-cluster bootstrap (50 specimens × 4 photos) widens CIs but changes no decision; last-epoch sensitivity also leaves conclusions unchanged.
- All metrics and bootstrap results were independently recomputed from saved predictions and matched (55/55 checks PASS; numeric difference ≤ 3.1e-8 from float32 CSV round-trip).

---

## 2. Research question

> **“How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?”**

Operationalised for 10 fruit/vegetable classes (`class_id` 0–9: apple, banana, bell_pepper, carrot, cucumber, lemon, onion, orange, potato, tomato) with E0 ScratchCNN vs E1 ResNet-18 (confirmatory) and E2 CLIP ViT-B/32 (exploratory, excluded from this evaluation).

---

## 3. Experimental design

| Item | Frozen value |
|---|---|
| Confirmatory models | **E0 ScratchCNN** (391,466 params; best epochs 5/5/5) and **E1 ResNet-18** (11,181,642 params; best epochs 5/4/4), seeds 0/1/2 |
| Preprocessing | `letterbox224_imagenet_v1` (letterbox 224 + ImageNet normalisation); no augmentation at evaluation |
| Seed policy | `seed_averaged_metrics` (approved): all three seeds; per-seed + mean ± SD; seed-averaged estimand inside bootstrap with identical resample indices; no probability ensemble |
| Bootstrap | B = 10,000; RNG seed 2026; percentile 95% CI (`method="linear"`); fixed labels 0..9, `zero_division=0` |
| Primary metric | Macro-F1 |
| Hypotheses | H1 domain drop (independent bootstrap, val 229 vs phone 200), H2 E1−E0 (paired bootstrap over 200 phone photos), H3a validation temperature scaling (Stage 7, frozen), H3b phone transfer of frozen T*, H4 selective gain at frozen thresholds (paired bootstrap; boundary `SA=0`, degeneracy rule `B0 ≥ 1%` or coverage 0) |
| Secondary analyses | Last-epoch sensitivity (approved), specimen-cluster sensitivity (approved; 50 specimens × 4 photos) |
| Evaluation | Single guarded execution via `src/evaluation/run_evaluation.py --mode phone_final_evaluation --i-authorize-phone-final-evaluation --seed-policy seed_averaged_metrics --include-last-epoch-sensitivity --device cpu --batch-size 32`; manifest SHA-256 + 200 per-file `sanitized_sha256` + `SHA256SUMS` (201 OK) verified before inference; 18 frozen artifacts verified; 12 checkpoint hashes verified |

No model was retrained; no temperature or threshold was refitted; no image was removed or altered; E2 CLIP was not evaluated on phone data.

---

## 4. Dataset overview

- **Web training pool:** 1,146 images (Open Images V7 585 + Wikimedia Commons 561); **validation:** 229 (19–32 per class), frozen fold 0.
- **Phone test set:** **200 photographs** = 10 classes × 20; **5 physical specimens per class** (50 specimens) × **4 lighting conditions** = 4 photos per specimen.
- **Conditions (balanced):** lighting — daylight 50, dim 50, flash 50, lamp 50; background — white 50, tabletop 50, black 50, wood 50; camera angle — close 50, top 50, 45deg 50, side 50. Background and angle are coupled to lighting by design (`white ↔ close`, `tabletop ↔ top`, `black ↔ 45deg`, `wood ↔ side`).
- All 200 images passed integrity checks (manifest SHA-256, per-file SHA-256, SHA256SUMS 201/201) and were decoded without error.

---

## 5. Model performance on web validation

Derived from frozen Stage 10 validation predictions (`results/final_phone_evaluation/web_validation_reference.json` records the source SHA-256 of every `val_predictions.csv`):

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | NLL |
|---|---:|---:|---:|---:|---:|
| E0 ScratchCNN | 0.6332 ± 0.0200 | 0.6446 ± 0.0162 | 0.6388 ± 0.0095 | **0.6271 ± 0.0242** | 1.1349 ± 0.0254 |
| E1 ResNet-18 | 0.9403 ± 0.0025 | 0.9447 ± 0.0021 | 0.9409 ± 0.0039 | **0.9419 ± 0.0025** | 0.2099 ± 0.0069 |

(mean ± sample SD across seeds 0–2; n = 229.)

---

## 6. Model performance on phone test

All 200 images predicted by each of the six best checkpoints (1,200 primary predictions).

| Run | Accuracy | Macro Precision | Macro Recall | Macro-F1 | NLL | ECE15 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scratchcnn_seed0` | 0.1200 | 0.0739 | 0.1200 | 0.0618 | 2.6310 | 0.2127 | 0.9742 |
| `scratchcnn_seed1` | 0.1200 | 0.1012 | 0.1200 | 0.0742 | 2.6798 | 0.2022 | 0.9753 |
| `scratchcnn_seed2` | 0.1100 | 0.0628 | 0.1100 | 0.0586 | 2.8771 | 0.2587 | 1.0187 |
| `resnet18_seed0` | 0.5100 | 0.5766 | 0.5100 | 0.4502 | 1.3680 | 0.1699 | 0.6356 |
| `resnet18_seed1` | 0.4750 | 0.4099 | 0.4750 | 0.3924 | 1.4050 | 0.2282 | 0.6906 |
| `resnet18_seed2` | 0.4950 | 0.5083 | 0.4950 | 0.4231 | 1.3664 | 0.1843 | 0.6492 |

**Mean ± sample SD across seeds (uncalibrated probabilities):**

| Model | Accuracy | Macro-F1 | NLL | ECE15 | Brier |
|---|---:|---:|---:|---:|---:|
| E0 ScratchCNN | 0.1167 ± 0.0058 | **0.0649 ± 0.0082** | 2.7293 ± 0.1303 | 0.2245 ± 0.0300 | 0.9894 ± 0.0254 |
| E1 ResNet-18 | 0.4933 ± 0.0176 | **0.4219 ± 0.0289** | 1.3798 ± 0.0219 | 0.1941 ± 0.0304 | 0.6585 ± 0.0286 |

**Per-class F1 (mean over 3 seeds):**

| Class | E0 F1 | E1 F1 | E1 precision / recall |
|---|---:|---:|---|
| apple | 0.000 | **0.000** | 0.000 / 0.000 (never predicted) |
| banana | 0.000 | 0.554 | 1.000 / 0.383 |
| bell_pepper | 0.000 | 0.553 | 0.597 / 0.517 |
| carrot | 0.085 | **0.030** | 0.167 / 0.017 |
| cucumber | 0.092 | 0.572 | 0.401 / 1.000 |
| lemon | 0.132 | 0.549 | 0.378 / 1.000 |
| onion | 0.188 | 0.613 | 0.526 / 0.750 |
| orange | 0.000 | 0.645 | 0.731 / 0.583 |
| potato | 0.152 | 0.529 | 0.515 / 0.583 |
| tomato | 0.000 | 0.174 | 0.667 / 0.100 |

(E0 never predicts apple, bell_pepper, orange, tomato; E1 never predicts apple and predicts carrot only twice over 600 evaluations. Confusion matrices: `results/final_phone_evaluation/figures/phone_confusion_matrices.png`.)

---

## 7. Domain performance drop

`Domain Drop = Validation Macro-F1 − Phone Macro-F1` (positive = performance lost outside the web domain). Primary estimate and 95% CI: pre-registered independent bootstrap (validation 229 and phone 200 resampled independently; per-seed Macro-F1 averaged over 3 seeds inside each replicate).

| Model | Validation Macro-F1 | Phone Macro-F1 | Drop (mean ± SD across seeds) | H1 estimate | 95% CI | Decision |
|---|---:|---:|---:|---:|---|---|
| E0 ScratchCNN | 0.6271 ± 0.0242 | 0.0649 ± 0.0082 | 0.5623 ± 0.0324 | **0.5623** | [0.4943, 0.6199] | **supported** |
| E1 ResNet-18 | 0.9419 ± 0.0025 | 0.4219 ± 0.0289 | 0.5200 ± 0.0281 | **0.5200** | [0.4653, 0.5827] | **supported** |

Per-seed drops: E0 0.5720 / 0.5261 / 0.5887; E1 0.4941 / 0.5498 / 0.5161 (all positive). **H1 as a whole: fully supported.**

---

## 8. H1–H4 results

| Hypothesis | Estimand | Estimate | 95% CI | Decision rule | Result |
|---|---|---:|---|---|---|
| **H1** E0 | seed-avg `MacroF1_val − MacroF1_phone` | 0.5623 | [0.4943, 0.6199] | Supported if > 0 and CI lower > 0 | **supported** |
| **H1** E1 | seed-avg `MacroF1_val − MacroF1_phone` | 0.5200 | [0.4653, 0.5827] | same | **supported** |
| **H2** E1 − E0 | seed-avg phone `MacroF1(E1) − MacroF1(E0)` | 0.3570 | [0.2943, 0.4116] | Supported if > 0 and CI lower > 0 | **supported** |
| **H3a** (validation, Stage 7) | validation NLL after − before (frozen T*) | all ΔNLL < 0 | conditional fit-consistency CI upper < 0 | conditional fit-consistency check | **passed for all 6 runs** |
| **H3b** (phone transfer) | phone NLL / ECE15 / Brier after − before (frozen T*) | worsened in all runs | per-seed paired bootstrap (Section 9) | improved if CI upper < 0; worsened if CI lower > 0 | **worsened: all 6 runs** (NLL, ECE15, Brier) |
| **H4** E0 | seed-avg `SA(τ) − full-coverage accuracy` | 0.0279 | [−0.0075, 0.0653] | Supported if > 0 and CI lower > 0; degeneracy rule | **inconclusive** |
| **H4** E1 | seed-avg `SA(τ) − full-coverage accuracy` | 0.2399 | [0.1669, 0.3142] | same | **supported** |

- **H2 secondary:** per-seed Δ 0.3884 [0.3147, 0.4546], 0.3182 [0.2515, 0.3769], 0.3645 [0.2940, 0.4252]; all three seeds positive, all three per-seed CI lower bounds > 0. Accuracy difference +0.3767 [0.3017, 0.4500]. Per-class F1 difference is largest for orange (+0.645), banana (+0.554), bell_pepper (+0.553), cucumber (+0.480), onion (+0.426), lemon (+0.416), potato (+0.377), tomato (+0.174); apple 0.000; carrot −0.054 [−0.187, 0.063] (E1 also fails carrot).
- **H3a** is a conditional fit-consistency check on validation (not a generalisation CI); Stage 7 ECE15 improved for 4 runs, no detectable change for 2.
- **Interpretation limit (H2 vs domain drops):** H2 tests whether E1 outperforms E0 on the phone test set; it does **not** test whether E1's domain drop is statistically smaller than E0's. The observed difference between domain drops is 0.5623 − 0.5200 = 0.0423; no confirmatory hypothesis or confidence interval was defined for this difference, and none was computed.

---

## 9. Calibration results

Frozen validation-fitted temperatures applied unchanged to phone logits (`softmax(z / T*)`); **no refit on phone data**. Temperature scaling leaves `argmax`, accuracy and Macro-F1 exactly unchanged. H3b paired bootstrap over the 200 phone photos (B = 10,000, seed 2026, frozen T*):

| Run | T* | NLL before → after | ΔNLL [95% CI] | ECE15 before → after | ΔECE15 [95% CI] | ΔBrier [95% CI] | Result (NLL/ECE/Brier) |
|---|---:|---|---|---|---|---|---|
| `scratchcnn_seed0` | 0.6729 | 2.6310 → 3.0713 | +0.4403 [+0.3695, +0.5123] | 0.2127 → 0.3167 | +0.1040 [+0.0856, +0.1143] | +0.0851 | worsened / worsened / worsened |
| `scratchcnn_seed1` | 0.6700 | 2.6798 → 3.1576 | +0.4778 [+0.3987, +0.5581] | 0.2022 → 0.3036 | +0.1014 [+0.0778, +0.1201] | +0.0764 | worsened / worsened / worsened |
| `scratchcnn_seed2` | 0.7138 | 2.8771 → 3.3949 | +0.5178 [+0.4360, +0.5984] | 0.2587 → 0.3488 | +0.0901 [+0.0798, +0.0944] | +0.0779 | worsened / worsened / worsened |
| `resnet18_seed0` | 0.6533 | 1.3680 → 1.6566 | +0.2886 [+0.1981, +0.3838] | 0.1699 → 0.2831 | +0.1133 [+0.0799, +0.1359] | +0.0836 | worsened / worsened / worsened |
| `resnet18_seed1` | 0.6033 | 1.4050 → 1.8688 | +0.4637 [+0.3455, +0.5879] | 0.2282 → 0.3555 | +0.1273 [+0.0997, +0.1405] | +0.1093 | worsened / worsened / worsened |
| `resnet18_seed2` | 0.7383 | 1.3664 → 1.5558 | +0.1894 [+0.1283, +0.2545] | 0.1843 → 0.2709 | +0.0866 [+0.0433, +0.0944] | +0.0529 | worsened / worsened / worsened |

**Mean ± SD across seeds:** E0 ΔNLL +0.4787 ± 0.0387, ΔECE15 +0.0985 ± 0.0073, ΔBrier +0.0798 ± 0.0046; E1 ΔNLL +0.3139 ± 0.1389, ΔECE15 +0.1090 ± 0.0207, ΔBrier +0.0819 ± 0.0282.

**Interpretation:** validation-fitted temperature scaling did not transfer to the phone domain. Applying the frozen temperatures worsened NLL, ECE15, and Brier across all six runs. Since all frozen temperatures were below 1, scaling sharpened the predictive distributions, which was detrimental under the observed phone-domain shift; the reliability diagrams (`results/final_phone_evaluation/figures/phone_reliability_before_after.png`) provide supporting descriptive evidence. H3a (conditional validation fit-consistency) and H3b (transfer of frozen validation calibration to the phone domain) remain distinct: H3a passed on validation by construction of the fit, whereas H3b is the descriptive transfer result. A worsening after temperature scaling is evidence that these frozen validation temperatures did not transfer to the phone domain; it does not by itself prove that every baseline model was over-confident in every relevant sense. This is a genuine, pre-registered **negative result** (H3b); no temperature was refitted on phone data.

---

## 10. Selective prediction results

Primary confidence = uncalibrated max-softmax (`T = 1`); frozen validation thresholds `τ` (20th percentile of validation confidence; target 80% validation coverage; accept if `confidence ≥ τ`). No tuning on phone data.

| Run | τ (frozen) | Accepted | Coverage | Selective acc. | Selective risk | Selective gain | Selective Macro-F1 | AURC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scratchcnn_seed0` | 0.3325 | 93/200 | 0.465 | 0.1720 | 0.8280 | +0.0520 | 0.0551 | 0.8264 |
| `scratchcnn_seed1` | 0.3340 | 84/200 | 0.420 | 0.1310 | 0.8690 | +0.0110 | 0.0506 | 0.8497 |
| `scratchcnn_seed2` | 0.3352 | 107/200 | 0.535 | 0.1308 | 0.8692 | +0.0208 | 0.0551 | 0.8661 |
| `resnet18_seed0` | 0.8319 | 59/200 | 0.295 | 0.7966 | 0.2034 | +0.2866 | 0.5829 | 0.2884 |
| `resnet18_seed1` | 0.7820 | 84/200 | 0.420 | 0.6786 | 0.3214 | +0.2036 | 0.4530 | 0.3300 |
| `resnet18_seed2` | 0.8193 | 69/200 | 0.345 | 0.7246 | 0.2754 | +0.2296 | 0.5198 | 0.3028 |

**Summaries (mean ± SD across seeds):** E0 coverage 0.473 ± 0.058, selective accuracy 0.1446 ± 0.0238, gain +0.0279 ± 0.0214, AURC 0.8474 ± 0.0200; E1 coverage **0.353 ± 0.063**, selective accuracy 0.7333 ± 0.0595, gain +0.2399 ± 0.0425, AURC 0.3070 ± 0.0211.

**H4:** E0 inconclusive (ΔSA 0.0279, 95% CI [−0.0075, 0.0653]); E1 **supported** (ΔSA 0.2399, 95% CI [0.1669, 0.3142]); degeneracy trigger not reached (B0 = 0 for all seeds). **Coverage caveat:** selective prediction improves accuracy among accepted ResNet-18 predictions, but the frozen validation threshold transfers poorly in terms of coverage: only approximately 35.3% of phone images are accepted on average (29.5–42.0%), compared with the 80% target on validation. This is not a successful preservation of the original 80% operating point; a gain obtained at this coverage loss is not an unambiguous success. Respecting the pre-registration, the H4 statistical decision (E1 supported) is unchanged. Secondary temperature-scaled confidence (frozen secondary τ): E0 inconclusive (ΔSA 0.0210 [−0.0074, 0.0506], coverage 0.572); E1 supported (ΔSA 0.2146 [0.1466, 0.2842], coverage 0.375). Risk–coverage curves: `results/final_phone_evaluation/figures/phone_risk_coverage.png`.

---

## 11. Last-epoch sensitivity (secondary)

Pre-registered sensitivity: same independent bootstrap and Macro-F1 protocol using the last-epoch (epoch 5) checkpoints instead of best-validation checkpoints. For `scratchcnn_seed0/1/2` and `resnet18_seed0` the last-epoch state_dict is identical to `best_model.pt` (best epoch 5): best predictions were reused (no duplicate inference). For `resnet18_seed1/2` (best epoch 4) the last checkpoints differ and were evaluated separately; their epoch-5 validation Macro-F1 reproduces `history.csv` exactly (0.924205 / 0.934805).

| Model | H1 best: drop [95% CI] | H1 last-epoch: drop [95% CI] | Decision |
|---|---|---|---|
| E0 ScratchCNN | 0.5623 [0.4943, 0.6199] (supported) | 0.5623 [0.4943, 0.6199] (supported) | unchanged (identical weights) |
| E1 ResNet-18 | 0.5200 [0.4653, 0.5827] (supported) | **0.5243** [0.4688, 0.5866] (supported) | unchanged |

Per-run last-epoch phone Macro-F1 for the differing checkpoints: `resnet18_seed1` 0.3790 (best 0.3924), `resnet18_seed2` 0.4012 (best 0.4231). Conclusion: the domain-drop conclusion is not sensitive to best-vs-last checkpoint selection.

---

## 12. Specimen-cluster sensitivity (secondary)

Photo-level bootstrap is the pre-registered primary. The specimen-cluster bootstrap resamples the 50 physical specimens (4 photos each) as whole clusters, preserving within-specimen dependence. It never replaces the primary analysis.

| Estimate | Primary estimate [95% CI] | Primary result | Cluster estimate [95% CI] | Cluster result |
|---|---|---|---|---|
| H1 E0 domain drop | 0.5623 [0.4943, 0.6199] | supported | 0.5623 [0.4958, 0.6211] | supported |
| H1 E1 domain drop | 0.5200 [0.4653, 0.5827] | supported | 0.5200 [0.4581, 0.6120] | supported |
| H2 E1 − E0 | 0.3570 [0.2943, 0.4116] | supported | 0.3570 [0.2708, 0.4168] | supported |
| H4 E0 selective gain | 0.0279 [−0.0075, 0.0653] | inconclusive | 0.0279 [−0.0036, 0.0630] | inconclusive |
| H4 E1 selective gain | 0.2399 [0.1669, 0.3142] | supported | 0.2399 [0.1500, 0.3189] | supported |

Cluster CIs are wider (as expected for within-specimen correlation) but **no conclusion changes**.

---

## 13. Failure analysis (exploratory, descriptive)

From saved predictions and manifest metadata only — **no phone photograph was displayed or decoded in this analysis**; causes are not established causally.

- **Confusion structure (summed over 3 seeds; 60 evaluations per true class):**
  - **E0 ScratchCNN:** collapse to a few classes — predicts `onion` 386/600, `potato` 105/600, `carrot` 82/600; never predicts apple, bell_pepper, orange or tomato. Top confusion pairs: bell_pepper→onion 44, tomato→onion 43, carrot→onion 40, cucumber→onion 40, potato→onion 37, apple→onion 36, orange→onion 36, banana→onion 35.
  - **E1 ResNet-18:** predicted distribution apple 0, carrot 2, bell_pepper 52, cucumber 150, lemon 159, onion 87, potato 73, orange 48, banana 23, tomato 6. Top confusion pairs: **carrot→cucumber 39** (of 60), **apple→lemon 36**, **banana→cucumber 32**, **orange→lemon 25**, **tomato→onion 25**, **potato→lemon 24**, bell_pepper→cucumber 18, carrot→potato 18, apple→onion 16, tomato→bell_pepper 16. E1 predicts cucumber/lemon for many non-cucumber/non-lemon inputs and never predicts apple.
- **Accuracy by condition (mean over seeds):** E1 — daylight 0.540, dim 0.493, flash 0.540, **lamp 0.400**; background black 0.513, tabletop 0.533, white 0.533, **wood 0.393**; angle 45deg 0.513, close 0.533, top 0.533, **side 0.393** (lamp/wood/side are coupled by design). E0 — 0.100–0.147 across all conditions.
- **Specimen level:** E1 — 12/50 specimens with zero correct photos (all seeds), 13/50 fully correct, median specimen accuracy 0.500; E0 — 32/50 zero correct, 1/50 fully correct.
- **Seed agreement (200 images):** E1 correct on 3/3 seeds 86, 2/3 13, 1/3 12, 0/3 89; E0 16 / 6 / 10 / 168.
- **High-confidence errors (confidence ≥ 0.90):** E1 seed0 3, seed1 15, seed2 10 errors above 0.90 (e.g. `apple_s4_dim`→lemon conf 0.93–0.97 across seeds; `banana_s5_lamp`→cucumber 0.90; `carrot_s4_dim`→cucumber 0.93). E0: none (max confidence < 0.90).
- **Observation vs interpretation:** low accuracy under lamp/wood/side, apple→lemon and carrot→cucumber confusions, and high-confidence errors on apples/bananas/carrots are observations from saved predictions; whether they arise from colour/texture shift, lighting/colour cast, framing or class-similarity is a hypothesis not separable from this test design (lighting, background and angle are coupled; no visual coding was performed).

---

## 14. Limitations

- **Small phone test set:** 200 photos (20 per class; 50 specimens) from one phone (iPhone 15 Pro Max) and one collection environment; three seeds only; generalisation beyond this device/environment is not established.
- **Non-independent photos:** four photographs per specimen are correlated; specimen-cluster CIs are wider (decisions unchanged), and the photo-level primary bootstrap likely understates uncertainty.
- **Coupled shift factors:** lighting, background and camera angle are coupled by design; the domain drop is a **total** web→phone effect, not a causal attribution to one factor. Composition also differs (balanced phone test vs imbalanced web validation; source–class confounding in the web pool).
- **Validation selection optimism:** checkpoints, `T*` and `τ` were selected/fitted on the same 229 validation images; last-epoch sensitivity addresses part of this and leaves conclusions unchanged.
- **Calibration/threshold transfer failure:** validation-fitted `T* < 1` worsened phone calibration for every run; frozen thresholds yielded 29.5–53.5% coverage instead of 80%. Both are reported as results and were not tuned away.
- **Bootstrap approximations:** percentile intervals for Macro-F1/ECE are approximate (non-linear statistics, small per-class counts, 10,000 replicates); no BCa correction.
- **Dataset provenance:** web-pool limitations documented in `docs/dataset_provenance_errata.md`.
- **Exploratory scope:** failure analysis is descriptive (aggregate prediction patterns and manifest metadata, no visual inspection) and **not causal**; E2 CLIP was not evaluated on phone data.

---

## 15. Scientific conclusion

**How much does the image classifier lose outside the web domain, and can it tell when it is unsure?**

1. **The loss is large.** Seed-averaged phone Macro-F1 drops by **0.562** (95% CI [0.494, 0.620]) for ScratchCNN and by **0.520** (95% CI [0.465, 0.583]) for ResNet-18; both H1 results are **supported**. On phone photos, E0 is near chance (Macro-F1 0.065 ± 0.008; accuracy 0.117) while E1 retains partial ability (Macro-F1 0.422 ± 0.029; accuracy 0.493).
2. **ResNet-18 substantially outperforms ScratchCNN on the phone test set:** H2 supports E1 > E0 by **0.357 Macro-F1** (95% CI [0.294, 0.412]) with consistent seed direction; this is a system-level comparison of two model configurations. Both models nevertheless experience severe domain degradation. Although the observed domain drop is numerically smaller for ResNet-18 (0.520 vs 0.562; difference 0.0423), the experiment did not separately test the statistical significance of the difference between domain drops (H2 compares phone performance, not drop magnitudes; no confirmatory hypothesis or CI was defined for the drop difference).
3. **Validation-fitted temperature scaling did not transfer to the phone domain:** applying the frozen temperatures (all `T* < 1`) **worsened** NLL, ECE15 and Brier on phone test for all six runs (H3b descriptive negative result). Since all frozen temperatures were below 1, scaling sharpened the predictive distributions, which was detrimental under the observed phone-domain shift. H3a (conditional validation fit-consistency) and H3b (phone transfer) are kept distinct; no temperature was refitted on phone data.
4. **Selective prediction remains partially useful but the operating point breaks:** for E1, the frozen threshold gives a **supported** selective gain of +0.240 (95% CI [0.167, 0.314]) at only **35.3% coverage**; for E0 the gain is small and **inconclusive** (Δ +0.028 [−0.0075, 0.0653], coverage 47.3%). This is not a successful preservation of the original 80% operating point: the 80%-coverage validation policy does not transfer.
5. **Conclusions remain unchanged under the pre-registered sensitivity analyses:** specimen-cluster bootstrap widens CIs without changing any decision; last-epoch checkpoints give the same domain-drop conclusions.

Overall: the systems answer the “how much is lost” question clearly (large drop for both models; ResNet-18 retains substantially better phone-domain performance, while both models experience severe domain shift), and give an honest “no” to whether validation-fitted calibration and thresholds remain reliable outside the lab.

### Slide-ready summary table

| | Web validation Macro-F1 | Phone Macro-F1 | Domain drop [95% CI] | Phone accuracy | Calibration transfer (H3b) | Selective gain [95% CI] (coverage) |
|---|---:|---:|---|---:|---|---|
| **E0 ScratchCNN** | 0.627 ± 0.024 | 0.065 ± 0.008 | **0.562** [0.494, 0.620] | 0.117 | worsened (all seeds) | +0.028 [−0.008, 0.065] (0.473) — inconclusive |
| **E1 ResNet-18** | 0.942 ± 0.003 | 0.422 ± 0.029 | **0.520** [0.465, 0.583] | 0.493 | worsened (all seeds) | **+0.240** [0.167, 0.314] (0.353) — supported |
| **E1 − E0 (H2)** | — | **+0.357** [0.294, 0.412] | — | **+0.377** [0.302, 0.450] | — | — |

*Slide note:* H2 compares phone Macro-F1 between the models; the difference between their domain drops (0.0423) was not separately tested. Selective gain for E1 is supported at 35.3% mean coverage, not at the 80% validation target.

---

## 16. Reproducibility information

- **Protocol:** `final_experiment_freeze_v1.0_2026-12-21`; seed policy `seed_averaged_metrics` (approved); dataset version `train-693c32d1_val-4582ace7`; phone manifest SHA-256 `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`; 18 frozen artifacts verified (0 mismatches); 12/12 checkpoint hashes verified.
- **Best checkpoints used:** `scratchcnn_seed0/1/2` `9e57d91b…` / `38acdb54…` / `9eab11c2…`; `resnet18_seed0/1/2` `bcee6078…` / `3cf4974a…` / `589722f3…`. **Last-epoch checkpoints used (differing runs only):** `resnet18_seed1` `e2b6d51a…` (epoch 5), `resnet18_seed2` `3d01aabc…` (epoch 5).
- **Evaluation execution:** `src/evaluation/run_evaluation.py`, `--mode phone_final_evaluation --i-authorize-phone-final-evaluation --seed-policy seed_averaged_metrics --include-last-epoch-sensitivity --device cpu --batch-size 32`; status `COMPLETED`; timestamps UTC 2026-12-20T21:31–21:32.
- **Environment:** Python 3.12.9, torch 2.14.0, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, pillow 13.0.0, matplotlib 3.10.7; macOS arm64; CPU; batch size 32.
- **Outputs:**
  - `predictions/` — 6 primary prediction CSV files (`<run_id>.csv`, 200 rows each) + 2 last-epoch sensitivity files (`resnet18_seed1_last.csv`, `resnet18_seed2_last.csv`, 200 rows each);
  - `results/final_phone_evaluation/` — `final_evaluation_results.json` (H1–H4, sensitivities), `phone_metrics.json` (full metrics per run), `run_metadata.json`, `verification_report.json` (+ `.sha256`), `dataset_summary.json`, `phone_manifest_metadata.csv`, `web_validation_reference.json`, `last_epoch_sensitivity/{last_epoch_phone_metrics.json, validation_predictions/resnet18_seed{1,2}.csv}`, `figures/` (10 figures);
  - `notebooks/07_Final_Domain_Shift_Analysis.ipynb` (executed, 0 errors; reads saved results only, no inference, no phone image access).
- **Independent verification (`verification_report.json`):** **55/55 checks PASS** — 8 prediction files validated (200 rows, schema, simplex, argmax, accepted, provenance), metrics recomputed and matched (numeric tolerance 1e-6; max observed difference 3.08e-08 due to float32 CSV round-trip), H1/H2/H3b/H4 bootstrap results recomputed from saved predictions, specimen-cluster and last-epoch sensitivities recomputed, manifest integrity (SHA256SUMS 201 OK, 200 file hashes, manifest hash) confirmed. Verification report SHA-256 `ae5179a36679e00b405ab5dc5ff3e42d3a8e1cb15d2ac56b2f147fc7aa37bd18`.
- **Selected output SHA-256 (full list in `verification_report.json.output_sha256`):**

| File | SHA-256 |
|---|---|
| `predictions/scratchcnn_seed0.csv` | `28b9d5b636c3a48a…` |
| `predictions/resnet18_seed0.csv` | `86f2bcff1c063a29…` |
| `predictions/resnet18_seed1_last.csv` | `3bd970223a16d5fc…` |
| `predictions/resnet18_seed2_last.csv` | `ee65bce378ab06ed…` |
| `results/final_phone_evaluation/final_evaluation_results.json` | `4d0f5c7330b8a3b6…` |
| `results/final_phone_evaluation/phone_metrics.json` | `9d1a84d8e9a11ea0…` |
| `results/final_phone_evaluation/run_metadata.json` | `45817416c452e7f2…` |
| `results/final_phone_evaluation/verification_report.json` | `2b037b1ba52ccce3…` |

- **Deviations:** none from the frozen statistical protocol. Implementation notes: (i) the pipeline stores `hypotheses` in `final_evaluation_results.json` nested as `hypotheses.hypotheses` with `hypotheses.sensitivity_specimen_cluster` (superseded structure; interpreted consistently in verification/notebook); (ii) the authorization-status constant `PHONE_TEST_ACCESS_STATUS` was updated to `authorized_stage13b_2026-12-21` to reflect the explicit Stage 13B authorization (no statistical effect); (iii) no failed/missing samples; no phone data modified.
