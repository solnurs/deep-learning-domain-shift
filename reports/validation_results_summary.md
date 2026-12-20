# Validation Results Summary (Stage 10)

**Date:** 2026-12-21 (Stage 10 — **historical validation-stage analysis**)
**Scope:** web validation split only (`data/manifests/val.csv`, 229 images) — **not** the phone test set.
**Reproducible record:** [`notebooks/06_Validation_Results_and_Analysis.ipynb`](../notebooks/06_Validation_Results_and_Analysis.ipynb) (executed top-to-bottom, 0 errors; all numbers below are reproduced there from the frozen artifacts).
**Companion documents:** [`README.md`](../README.md), [`docs/hypothesis_preregistration.md`](../docs/hypothesis_preregistration.md), [`docs/clip_exploratory_protocol.md`](../docs/clip_exploratory_protocol.md), [`docs/dataset_provenance_errata.md`](../docs/dataset_provenance_errata.md), [`docs/model_artifacts.md`](../docs/model_artifacts.md), [`docs/final_experiment_protocol.md`](../docs/final_experiment_protocol.md), [`docs/evaluation_pipeline.md`](../docs/evaluation_pipeline.md), [`reports/final_phone_evaluation_report.md`](final_phone_evaluation_report.md).

> **Historical validation-stage document (Stage 10; preserved).** This report was written **before** the single final phone-test evaluation and contains only the web-validation analysis. Its original sections and numbers are preserved unchanged; no phone-test results are mixed into them. The final phone-test evaluation was subsequently performed once in Stage 13B (2026-12-21); for results and interpretation see [`reports/final_phone_evaluation_report.md`](final_phone_evaluation_report.md), [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](../notebooks/07_Final_Domain_Shift_Analysis.ipynb) and the status update at the end of this file.

**Research question:** *How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?*

> **Explicit statement (as of Stage 10; historical):** at the time of this validation-stage analysis, the phone test set (`data/test_phone/`, 200 photos, locked by tag `test-set-lock`) had **not** been evaluated and no phone-test metric existed. Nothing in this Stage 10 summary is a domain-shift estimate or a phone-domain finding. The single final phone-test evaluation was performed later in Stage 13B; see [§11](#11-post-validation-status-update-added-in-stage-14-quality-gate) and the final report.

---

## 1. Scope and protocol distinction

| Experiment | Paradigm | Runs | Status in this project |
|---|---|---|---|
| **E0 ScratchCNN** | Supervised training from random initialisation | 3 seeds (0, 1, 2) | **Confirmatory** (H1–H4 in `docs/hypothesis_preregistration.md`) |
| **E1 ResNet-18** | Supervised transfer learning (ImageNet V1 weights, full fine-tuning) | 3 seeds (0, 1, 2) | **Confirmatory** (H1–H4) |
| **E2 CLIP ViT-B/32** | Zero-shot vision–language classification (no task-specific training) | 1 evaluation | **Exploratory** (separate dated amendment; outside H1–H4) |

- E0/E1 results are recomputed from the frozen `experiments/runs/<run_id>/val_predictions.csv` and cross-checked against `run_status.json` and the frozen `experiments/calibration/calibration_metrics.csv` (baseline columns).
- E2 results are read from the frozen `experiments/clip/metrics.json`.
- E0/E1 use letterbox + ImageNet-normalisation preprocessing; E2 uses the official CLIP preprocessing. E2 is **not** part of the confirmatory hypotheses and does not replace E0/E1.

---

## 2. Validation dataset

- **Web validation split:** 229 images, 10 classes, canonical `class_id` order 0–9: apple 19, banana 25, bell_pepper 19, carrot 27, cucumber 20, lemon 20, onion 22, orange 24, potato 32, tomato 21.
- **Train split:** 917 images (total web dataset 1,146). Split: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, fold 0, group-aware; 29/29 integrity checks pass.
- **Sources:** validation Open Images 118 / Commons 111. Source–class confounding remains (apple, banana, tomato: Open Images only; lemon, onion: Commons only).
- **Manifest SHA-256:** `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f` (`val.csv`), unchanged.

---

## 3. Main comparison (web validation, n = 229)

**E0/E1:** mean ± sample SD across seeds 0–2 (best checkpoint per seed, selected on validation Macro-F1). **E2:** single exploratory zero-shot run.

| Model | Accuracy | Macro Precision | Macro Recall | Macro-F1 | NLL |
|---|---:|---:|---:|---:|---:|
| **E0 ScratchCNN** (3 seeds) | 0.6332 ± 0.0200 | 0.6446 ± 0.0162 | 0.6388 ± 0.0095 | **0.6271 ± 0.0242** | 1.1349 ± 0.0254 |
| **E1 ResNet-18** (3 seeds) | 0.9403 ± 0.0025 | 0.9447 ± 0.0021 | 0.9409 ± 0.0039 | **0.9419 ± 0.0025** | 0.2099 ± 0.0069 |
| **E2 CLIP ViT-B/32** (exploratory, 1 run) | 0.9476 | 0.9472 | 0.9465 | **0.9456** | 0.2039 † |

† **E2 NLL is exploratory:** it uses the pretrained CLIP logit scale (`exp(model.logit_scale) ≈ 100`); the softmax over cosine-similarity logits is not calibrated and no temperature scaling was applied to E2. It is **not** directly comparable to E0/E1 NLL.

**Per-seed values (E0/E1, recomputed from saved predictions):**

| Run | Accuracy | Macro-F1 | NLL | Best epoch |
|---|---:|---:|---:|---:|
| `scratchcnn_seed0` | 0.637555 | 0.633821 | 1.110046 | 5 |
| `scratchcnn_seed1` | 0.611354 | 0.600319 | 1.160898 | 5 |
| `scratchcnn_seed2` | 0.650655 | 0.647295 | 1.133642 | 5 |
| `resnet18_seed0` | 0.943231 | 0.944243 | 0.205859 | 5 |
| `resnet18_seed1` | 0.938865 | 0.942194 | 0.205921 | 4 |
| `resnet18_seed2` | 0.938865 | 0.939190 | 0.217898 | 4 |

**Interpretation (descriptive only):**

- E1 clearly outperforms E0 on web validation (Macro-F1 +0.3147) and is much more stable across seeds.
- E2 has the highest observed validation Accuracy/Macro-F1, but the margin over the E1 seed mean is small (Accuracy +0.0073, Macro-F1 +0.0037). This is one zero-shot run under a different paradigm, preprocessing and logit definition; **no statistical superiority is claimed** (no hypothesis test or CI is defined for E2 on validation).
- **No confidence intervals are computed in this stage** for the validation E0–E1 or E1–E2 differences; the confirmatory CIs (H1, H2, H3b, H4) are defined on the phone test set and had not been evaluated at Stage 10 (evaluated later in Stage 13B; see the final report).

---

## 4. Confusion patterns (web validation)

- **E1 ResNet-18 — 41 misclassifications over 3 seeds (21 unique images):** dominant family onion ↔ potato (onion → potato 8, potato → onion 6), then cucumber → potato 5, bell_pepper → cucumber 4, bell_pepper → orange 3, orange → apple 3.
- **E0 ScratchCNN — 252 misclassifications over 3 seeds:** widely spread — potato → onion 30, banana → lemon 17, potato → carrot 12, lemon → banana 10, onion → potato 10, orange → carrot 10, apple → bell_pepper 9.
- **E2 CLIP — 12 misclassifications (n = 229):** scattered single images — lemon/orange confusion, orange → apple, tomato → bell_pepper (2), potato → apple, bell_pepper → cucumber, cucumber → potato, onion → carrot, banana → apple, carrot → orange.

The frozen E2 confusion matrix is `experiments/clip/confusion_matrix.png` (raw counts, n = 229); E0/E1 matrices are in `reports/figures/confusion_matrices_e0_e1.png`.

---

## 5. Calibration findings (web validation only; frozen Stage 7 artifacts)

- **Method:** one scalar temperature `T*` per (model, seed), fitted on the 229 validation images by minimising NLL of `softmax(z/T)`; bounded optimisation on `log T ∈ [log 0.05, log 50]`, dense-grid verified; `T*` never fitted on phone data. Temperature scaling does not change `argmax`, accuracy or Macro-F1 (exact change 0 for all six runs; `boundary_hit = False` for all six).
- **Frozen artifacts:** `experiments/calibration/` (7 files; internal audit 57/57 PASS, `phone_test_used = false`).

| Run | T* | NLL before → after | ECE15 before → after | Brier before → after | H3a classification | ECE classification |
|---|---:|---|---|---|---|---|
| `scratchcnn_seed0` | 0.672923 | 1.110046 → 1.044086 | 0.148267 → 0.039190 | 0.515560 → 0.481502 | conditional fit-consistency check passed | improved |
| `scratchcnn_seed1` | 0.670006 | 1.160898 → 1.094692 | 0.141048 → 0.062568 | 0.539624 → 0.505990 | conditional fit-consistency check passed | no detectable change |
| `scratchcnn_seed2` | 0.713751 | 1.133642 → 1.086966 | 0.161215 → 0.076916 | 0.530559 → 0.501987 | conditional fit-consistency check passed | improved |
| `resnet18_seed0` | 0.653270 | 0.205859 → 0.174195 | 0.053093 → 0.041168 | 0.095641 → 0.088621 | conditional fit-consistency check passed | no detectable change |
| `resnet18_seed1` | 0.603260 | 0.205921 → 0.165624 | 0.061602 → 0.040250 | 0.094651 → 0.090063 | conditional fit-consistency check passed | improved |
| `resnet18_seed2` | 0.738270 | 0.217898 → 0.197835 | 0.057603 → 0.023068 | 0.098384 → 0.094130 | conditional fit-consistency check passed | improved |

**Mean ± sample SD across seeds (descriptive):**

| Model | NLL before → after | ECE15 before → after | Brier before → after |
|---|---|---|---|
| E0 ScratchCNN | 1.1349 ± 0.0254 → 1.0752 ± 0.0273 (Δ −0.0596) | 0.1502 ± 0.0102 → 0.0596 ± 0.0190 (Δ −0.0906) | 0.5286 ± 0.0122 → 0.4965 ± 0.0131 (Δ −0.0321) |
| E1 ResNet-18 | 0.2099 ± 0.0069 → 0.1792 ± 0.0167 (Δ −0.0307) | 0.0574 ± 0.0043 → 0.0348 ± 0.0102 (Δ −0.0226) | 0.0962 ± 0.0019 → 0.0909 ± 0.0029 (Δ −0.0053) |

**Reading:**

- All frozen `T*` are below 1 (0.60–0.74), i.e. the models are on average under-confident on validation; scaling reduces NLL, ECE15 and Brier for all six runs with unchanged labels/accuracy/Macro-F1.
- **H3a is a conditional fit-consistency check on the validation images** (paired bootstrap, B = 10,000, seed 2026, percentile linear, `T*` fixed), **not** a generalisation confidence interval. **H3b** (transfer of frozen `T*` to phone-test NLL/ECE/Brier) had **not** been evaluated at Stage 10; it was evaluated later in Stage 13B (see the final report).
- E2 CLIP was not calibrated (per the exploratory protocol); its softmax is not treated as a calibrated probability.

---

## 6. Selective prediction findings (web validation only; frozen Stage 7 artifacts)

- **Primary confidence:** uncalibrated max-softmax probability `max_c p(y=c | x)` (T = 1).
- **Frozen threshold rule:** `τ = numpy.percentile(validation confidence, 20, method="linear")` per (model, seed), targeting 80% validation coverage; accept if `confidence ≥ τ` (ties accepted). Achieved validation coverage: **183/229 = 0.799127** for every run; 0 ties at τ.
- **AURC:** pre-registered discrete AURC over the validation risk–coverage curve (secondary summary; lower is better). Temperature-scaled confidence is a secondary sensitivity analysis stored in `selective_metrics.csv` and is not the primary protocol.

| Run | τ (primary) | Coverage | Selective accuracy | Selective risk | Selective gain | Selective Macro-F1 | AURC (prereg.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scratchcnn_seed0` | 0.332474 | 0.799127 | 0.699454 | 0.300546 | +0.061899 | 0.692302 | 0.198681 |
| `scratchcnn_seed1` | 0.334034 | 0.799127 | 0.693989 | 0.306011 | +0.082635 | 0.674450 | 0.204938 |
| `scratchcnn_seed2` | 0.335156 | 0.799127 | 0.699454 | 0.300546 | +0.048799 | 0.690243 | 0.216500 |
| `resnet18_seed0` | 0.831946 | 0.799127 | 0.989071 | 0.010929 | +0.045840 | 0.989402 | 0.006217 |
| `resnet18_seed1` | 0.782032 | 0.799127 | 1.000000 | 0.000000 | +0.061135 | 1.000000 | 0.004764 |
| `resnet18_seed2` | 0.819335 | 0.799127 | 0.983607 | 0.016393 | +0.044742 | 0.985027 | 0.007028 |

**Model means (descriptive):** E0 selective accuracy 0.6976, AURC 0.2067; E1 selective accuracy 0.9909, AURC 0.0060.

**Reading:**

- On validation, rejecting the least-confident 20% removes almost all E1 errors (selective risk 0.0–0.016) and improves E0 selective accuracy only modestly (selective risk ≈ 0.30).
- These operating points are **descriptive validation statistics**, frozen as inputs for the future phone-test evaluation. **H4 is not confirmed on validation:** the confirmatory H4 paired-bootstrap test on phone photos with frozen τ (boundary convention and degeneracy rule in the preregistration) had **not** been run at Stage 10 (performed later in Stage 13B; see the final report).

---

## 7. Observed error patterns (web validation; evidence-based)

Visual inspection of misclassified web-validation images was performed on 2026-12-21; categories are **hypotheses supported by the images**, not ground truth. Full error tables and representative images are in notebook 06 (§7) and `reports/figures/validation_error_examples.png`.

| Category (evidence-supported) | Examples | Observation |
|---|---|---|
| **Visually/colour-similar classes** | E1: `commons_671cb22463ad` potato→onion (3/3); `commons_7313d7301968` onion→potato (2/3, conf 0.91–0.93); `commons_935bdf29c087` potato→onion (2/3); `commons_1349b0c291aa` bell_pepper→cucumber (3/3); `oi_38422f7c66611327` bell_pepper→orange (3/3); `commons_6dffe0ee3949` lemon→orange. E2: `oi_16e824cf3da6b4d3` tomato→bell_pepper; `commons_504ab7717d02` potato→apple | Red/purple/yellow potatoes; red onions; dark purple potatoes; elongated green peppers; orange-coloured bell pepper; yellow lemons; ribbed red-orange tomato; red-skinned potatoes. |
| **Multi-class content / cluttered scenes** | `oi_132fc68df66515b0` orange→apple (E1+E2; title "apples and oranges 2"); `commons_61efeba088b4` orange→lemon; `commons_dfa07be53012` lemon→orange (E2); `commons_f576aff5a523` onion→potato; `commons_291e82277f09` onion→bell_pepper; `oi_55bde2e2deda1c41` carrot→potato; `commons_443964e6c28d` onion→potato | Mixed produce in one frame (apples+oranges; lemons+oranges; onions+potatoes; coloured carrots with potatoes in background); market displays with other produce/flowers. |
| **Atypical appearance / variety** | `commons_1b8b3c2d222b` bell_pepper→cucumber (conf 0.22); `commons_54694565a5a9` cucumber→potato (E1+E2); `commons_99b64ea0a267` lemon→apple (E2); `oi_eec1802f20e12551` banana→carrot/cucumber; `commons_8aeac01826c0` cucumber→potato (3/3) | Dark purple bell pepper; large yellow-brown overripe cucumber; green lemons in a crate; yellow-green/reddish plantains; small dark-green cucumbers wrapped in white paper. |
| **Lighting / colour cast / occlusion** | `commons_0763a4cdb93d` potato→lemon; `oi_1f416e98dd973d9a` banana→apple (E2); `oi_9b7cd1ff3c1a1478` tomato→bell_pepper (E2); `commons_3973b8614c33` onion→carrot (E2); `oi_c3f1f2f4436f43c8` orange→lemon (E2); `oi_1aff4947aac54744` banana→cucumber | Potatoes in an orange mesh sack under warm dim light; overexposed warm banana crop; dark red-lit tomato close-up; onion braids with flowers; yellow-orange citrus on a plate; banana on dark wooden slats. |
| **Possible label/crop ambiguity (hypothesis)** | `oi_132fc68df66515b0` (apples + orange; mixed-class); `oi_7653aa45fa21205e` carrot→orange/tomato in a bento-box crop (title "MORE soba bento"); `commons_61efeba088b4`; `commons_dfa07be53012` | Images that appear mixed-class or meal-context, conflicting with the documented mixed-class / processed-dish rejection rules. Flagged for review as **possible** label ambiguity — not a confirmed label error. |

- **High-confidence errors (confidence ≥ 0.90):** only E1 ResNet-18, 3 instances across seeds, all **onion → potato** (`commons_7313d7301968` seeds 0 and 2, conf 0.911 / 0.929; `commons_364570d6bc01` seed 2, conf 0.920). No E0 error reaches 0.90.
- **E2 margins:** all 12 CLIP errors have a small top-1 − top-2 similarity margin (0.002–0.040), consistent with low separation between class prompts for those images; raw similarities are not calibrated probabilities.

---

## 8. Figures (new files in `reports/figures/`; frozen CLIP figure reused)

| Figure | File | Source |
|---|---|---|
| Validation performance comparison E0/E1/E2 | `reports/figures/validation_model_comparison.png` | saved `val_predictions.csv`, `experiments/clip/metrics.json` |
| Confusion matrices E0/E1 (sum over seeds) | `reports/figures/confusion_matrices_e0_e1.png` | saved `val_predictions.csv` |
| Confusion matrix E2 CLIP (existing, reused) | `experiments/clip/confusion_matrix.png` | frozen E2 artifact |
| Reliability diagrams before/after temperature scaling | `reports/figures/reliability_before_after.png` | frozen `reliability_data.csv`, `calibration_metrics.csv` (via `src.calibration.plot_reliability_before_after`) |
| Risk–coverage curves (validation) | `reports/figures/risk_coverage_curves.png` | saved `val_predictions.csv` + frozen `selective_metrics.csv` operating points (via `src.calibration.plot_risk_coverage`) |
| Web dataset class distribution | `reports/figures/dataset_class_distribution.png` | frozen `train.csv`, `val.csv` |
| Representative validation misclassifications | `reports/figures/validation_error_examples.png` | local `data/raw/` web validation images (shown only when present; not in Git) |

No existing frozen artifact was modified; existing figures were reused (only the E2 confusion matrix existed; all other figures are new).

---

## 9. Limitations

- **Web validation only (n = 229; 19–32 images per class).** No domain-shift estimate and no phone-domain conclusion.
- **Selection optimism:** E0/E1 checkpoints were selected on this same validation split (highest validation Macro-F1 rule), and `T*` / τ were fitted on it; validation metrics are therefore not unbiased generalisation estimates.
- **Source–class confounding:** apple, banana, tomato only from Open Images; lemon, onion only from Commons.
- **Different paradigms:** E0/E1 supervised training vs E2 zero-shot; different preprocessing and logit definitions. Validation comparison with E2 is descriptive; no CI or test is defined for E2.
- **E2 NLL exploratory**; no calibration or selective prediction for CLIP.
- **Manual visual error categories** are hypotheses from representative images, not an exhaustive per-item code; causes are not established.
- **Transfer unverified (as of Stage 10):** `T*`, τ and the models had not yet been applied to the phone test set (H1, H2, H3b, H4 pending at that time). This was addressed by the single final phone-test evaluation in Stage 13B; see the final report.
- Calibration reliability bins are sparse on 229 images (ECE is noisy); ECE is not a proper scoring rule.

---

## 10. Open questions for the phone-domain evaluation (not performed at Stage 10)

1. How large is the Macro-F1 drop from web validation to phone photos for E0 and E1 (H1), and how do E1 and E0 compare on the same phone photos (H2)?
2. Does the frozen validation temperature transfer to phone-test NLL / ECE / Brier (H3b)?
3. Does the frozen selective threshold improve phone selective accuracy over full-coverage accuracy (H4)?
4. Do the validation error patterns (look-alike produce, clutter, lighting, atypical variety) persist or change under phone photography?
5. How does exploratory E2 CLIP behave on the phone domain (would require a separate dated amendment)?

**As of Stage 10, no phone-test evaluation had been performed; the next evaluation on `data/test_phone/` had to be a single guarded evaluation after all decisions were frozen.** This evaluation was subsequently performed once in Stage 13B (2026-12-21).

---

## 11. Post-validation status update (added in Stage 14 quality gate)

- This document remains the **historical Stage 10 validation-only report**; its original analysis, tables, figures and numbers are preserved unchanged, and no phone-test results are merged into them.
- The single guarded final phone-test evaluation was performed once on **2026-12-21 (Stage 13B)** under the frozen protocol `final_experiment_freeze_v1.0_2026-12-21`, after explicit authorization and without any tuning on phone data.
- Final phone-test results (H1–H4, calibration transfer, selective prediction, sensitivity analyses, failure analysis and limitations) are reported in [`reports/final_phone_evaluation_report.md`](final_phone_evaluation_report.md) and analysed in [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](../notebooks/07_Final_Domain_Shift_Analysis.ipynb); a short summary appears in [`README.md`](../README.md#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).
- E2 CLIP remains exploratory and was **not** evaluated on the phone test set.
