# Development Log — Can You Trust Your Model Outside the Lab?

**Project:** DSSC5113 Final Project — Option A (individual work)  
**Research question:** *How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?*

This document is a first-person record of how I planned, built, evaluated and documented the project. Early entries about project setup, data collection and training were reconstructed from Git history, saved manifests and experiment artifacts because contemporaneous notes were not kept for every step; those entries are marked as reconstructed. Entries covering validation, calibration, evaluation and final analysis summarize verified outputs saved in the repository. Detailed protocols, results tables and verification records are kept in the linked project documents rather than repeated here.

---

## Project Setup and Research Design (20 December 2026)

*Reconstructed from Git history and saved project configuration.*

I set up a notebook-first repository for an individual 10-class fruit and vegetable classification project with a fixed class mapping (IDs 0–9: apple, banana, bell_pepper, carrot, cucumber, lemon, onion, orange, potato, tomato) and the research question above. The design compared two supervised models — **E0 ScratchCNN** (random initialisation) and **E1 ResNet-18** (ImageNet-pretrained, fully fine-tuned) — each trained with random seeds 0, 1 and 2, plus an exploratory zero-shot **E2 CLIP ViT-B/32** evaluation on validation data only.

Before training, I wrote `docs/hypothesis_preregistration.md` with four confirmatory hypotheses: **H1** domain drop (validation Macro-F1 − phone Macro-F1) is positive for E0 and E1; **H2** E1 outperforms E0 on the same phone photos; **H3** temperature scaling fitted on validation is consistent with validation NLL (H3a) and transfers to phone NLL/ECE/Brier (H3b); **H4** the frozen validation selective threshold improves accuracy among accepted phone photos. I also fixed the primary metric (Macro-F1), resampling procedures, decision rules and the rule that the phone test set would be evaluated once after all choices were frozen. A documented budget amendment reduced the training schedule from the original 30/12 epochs to **5 epochs for both models** before any model result was reported; no hypothesis or decision rule changed.

## Phone Test-Set Collection and Freeze (20 December 2026)

*Reconstructed from the frozen manifest, checksums and Git history.*

I collected **200 real photographs** for the held-out phone test set: 10 classes × 20 photos, with 5 physical specimens per class (50 specimens) photographed under four lighting conditions (daylight, dim, flash, lamp; 50 photos each) on an iPhone 15 Pro Max. Backgrounds and camera angles are coupled to lighting by design (white↔close, tabletop↔top, black↔45deg, wood↔side), so lighting, background and angle effects cannot be separated in analysis.

I sanitised the evaluation copies to 1200×1600 JPEG files with EXIF removed (private HEIC originals were kept outside the repository) and recorded original-file hashes, sanitised SHA-256 hashes, specimen IDs and condition metadata in `data/test_phone/manifest.csv` and `SHA256SUMS`. The frozen set was committed and tagged **`test-set-lock`** (manifest SHA-256 `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`) **before training** and was not modified afterwards. Labeling rules were fixed before the freeze: only raw, whole, unprocessed produce; single-specimen phone photos; ambiguous or mixed/processed dishes rejected. Ambiguous phone cases were resolved before the freeze and documented in the README (for example, elongated sweet peppers remained `bell_pepper`, a Meyer-type lemon remained `lemon`, a yellow-orange orange remained `orange`, and ripeness/colour variation kept the botanical class).

## Web Dataset Collection, Screening and Provenance (20 December 2026)

*Reconstructed from manifests, download logs and the provenance errata.*

I assembled a **1,146-image web training pool** of 10 classes from two public sources: **585 Open Images V7** bounding-box crops (8 classes) and **561 Wikimedia Commons** images (all 10 classes). Accepted counts were apple 102, banana 102, bell_pepper 106, carrot 152, cucumber 112, lemon 100, onion 135, orange 109, potato 121 and tomato 107. I applied written labeling rules (whole raw produce; rejection of illustrations, packaging-only shots, mixed-class frames and ambiguous species), removed exact duplicates, grouped near-duplicates by perceptual hash, and kept all images of a near-duplicate group in the same split. Source–class confounding remained: apple, banana and tomato came only from Open Images, and lemon and onion only from Commons.

I documented provenance limitations transparently in `docs/dataset_provenance_errata.md`, including Open Images URL variants (532/585 accepted files were Flickr `_k` versions and 53/585 `_o`; 481/532 `_k` files were smaller than the recorded `original_size_bytes`), gaps in original URL/dimension metadata for 188 Step 1c records, 6 Commons records with an empty author field, and 46 Commons records with an empty licence URL. Raw web images are not redistributed in the repository; manifests retain source URLs, attribution, licence fields and hashes.

## Dataset Preparation, Group-Aware Splitting and Preprocessing (20 December 2026)

*Reconstructed from the frozen split artifacts and notebook 02.*

I split the 1,146-image pool with **StratifiedGroupKFold** (5 folds, shuffle, `random_state=42`, fold 0), using `class_name` as the target and `group_id` to keep near-duplicates in one split. The selected split contains **917 training images and 229 validation images** (19–32 validation images per class; 118 Open Images and 111 Commons validation images). All **29 integrity checks passed**: unique IDs, no train/validation image or group overlap, all group members in one split, no exact cross-split duplicates, no cross-split perceptual-hash pairs ≤ 8 bits, and no overlap with the frozen phone test set. The dataset version recorded in every run is `train-693c32d1_val-4582ace7`.

For both E0 and E1 I fixed a deterministic evaluation transform: aspect-preserving letterbox (longer side 224 px, centre-pad to 224×224 with zeros) followed by ImageNet normalisation. Training used conservative augmentation only (horizontal flip, ±15° rotation, colour jitter), defined in `src/data.py` and summarised in notebook 02.

## Model Development and Training (20 December 2026)

*Reconstructed from the saved configurations, histories, checkpoints and training notebook.*

- **E0 ScratchCNN** — a randomly initialised four-block CNN with Conv3×3–BatchNorm–ReLU–MaxPool blocks (channels 32 → 64 → 128 → 256), global average pooling, dropout 0.3 and a Linear(256 → 10) classifier (**391,466 parameters**).
- **E1 ResNet-18** — torchvision ResNet-18 initialised with ImageNet-1K V1 weights, final fully connected layer replaced by Linear(512 → 10) and **all layers fine-tuned** (**11,181,642 parameters**).
- **Loss and optimisation** — cross-entropy loss with AdamW (E0 learning rate 1e-3; E1 learning rate 1e-4; β = (0.9, 0.999), ε = 1e-8; weight decay 1e-4), batch size 32, 5 epochs, CosineAnnealingLR (`T_max = 5`, `η_min = 1e-6`), FP32 without AMP, no early stopping and seeds 0, 1, 2.
- **Checkpoint selection** — for each run I selected the epoch with the highest validation Macro-F1 (ties: lower validation NLL, then earlier epoch). Best epochs were 5/5/5 for E0 and 5/4/4 for E1, so the last-epoch sensitivity later reused identical weights for E0 and differed only for `resnet18_seed1` and `resnet18_seed2`.

The six runs were trained on a Google Colab GPU (Tesla T4). Training artifacts (`config.json`, `history.csv`, `run_status.json`, `val_predictions.csv`) and checkpoints were saved per run under `experiments/runs/<run_id>/`; checkpoints are not stored in Git history and were later published separately as a GitHub Release. GPU training is not bit-deterministic, so exact reproduction of reported numbers relies on the saved checkpoints and prediction files.

## Validation Analysis, Calibration and Selective Prediction (20 December 2026)

*Reconstructed from the saved validation predictions and frozen calibration artifacts; all values re-verified in later analysis.*

On the 229 web validation images, the six best checkpoints produced the following seed-averaged results (mean ± sample SD over seeds 0–2):

| Model | Accuracy | Macro-F1 | NLL | Brier | ECE15 |
|---|---:|---:|---:|---:|---:|
| E0 ScratchCNN | 0.6332 ± 0.0200 | 0.6271 ± 0.0242 | 1.1349 ± 0.0254 | 0.5286 ± 0.0122 | 0.1502 ± 0.0102 |
| E1 ResNet-18 | 0.9403 ± 0.0025 | 0.9419 ± 0.0025 | 0.2099 ± 0.0069 | 0.0962 ± 0.0019 | 0.0574 ± 0.0043 |

Per-seed validation Macro-F1 was 0.6338/0.6003/0.6473 for E0 and 0.9442/0.9422/0.9392 for E1. Error inspection showed that E1's errors were concentrated in visually or colour-similar pairs (especially onion ↔ potato), whereas E0's errors were widely spread. I noted that checkpoints, temperatures and thresholds were all selected on this same validation split, so validation numbers carry selection optimism and are not unbiased generalisation estimates.

**Calibration.** For each (model, seed) I fitted one temperature `T*` by minimising validation NLL of `softmax(z / T)` on the saved validation logits (bounded on log T ∈ [log 0.05, log 50], dense-grid verified), frozen in `experiments/calibration/`. All six temperatures were below 1 (range 0.6033–0.7383), consistent with the models being on average under-confident on validation. Temperature scaling left accuracy and Macro-F1 unchanged; the paired validation bootstrap (B = 10,000, seed 2026, `T*` fixed) confirmed a negative NLL delta in all six runs (conditional fit-consistency, **H3a passed 6/6**). ECE15 improved for four runs and showed no detectable bootstrap change for two. The seven calibration/selective artifacts — including the audit record (`phone_test_used = false`, 57/57 checks) — were frozen before the phone evaluation.

**Selective prediction.** Primary confidence was the uncalibrated maximum softmax probability. For each run I fixed `τ` at the 20th percentile of validation confidence (80% coverage target; accepted if confidence ≥ τ, ties accepted), yielding 183/229 = 0.799 validation coverage with no ties. On validation, selective accuracy was 0.694–0.699 for E0 and 0.984–1.000 for E1 (selective gain +0.049 to +0.083 and +0.045 to +0.061 respectively). These were descriptive validation operating points; **H4 was not confirmed on validation** because the confirmatory test belonged to the single phone-test evaluation. A temperature-scaled confidence threshold was stored only as a secondary sensitivity analysis. These artifacts became the frozen inputs for the final evaluation.

## Exploratory CLIP Evaluation (20–21 December 2026)

*Reconstructed from the frozen CLIP artifacts and notebook 05.*

As a separate exploratory experiment (outside H1–H4), I evaluated zero-shot **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, pinned Hugging Face revision `3d74acf9…`, weight SHA-256 recorded) on the **229 web validation images only**, under a dated preregistration amendment and a frozen protocol. The experiment used ten fixed prompts (`a photo of a {class}` in canonical class order), official CLIP preprocessing, and logits formed as cosine similarity × `exp(model.logit_scale)` (≈ 100); no prompt tuning, fine-tuning, calibration or selective-prediction analysis was applied. Validation results were **Accuracy 0.947598, Macro-F1 0.945563, exploratory NLL 0.203895**.

I treated E2 as exploratory: it uses a different paradigm, preprocessing and logit definition from E0/E1, its NLL is not directly comparable, and no hypothesis test or confidence interval was defined for it. Its validation Macro-F1 was highest observed by a small margin over E1, so I did not claim statistical superiority. E2 was **not evaluated on the phone test set**.

## Final Evaluation Protocol, Guarded Pipeline and Environment Freeze (21 December 2026)

Before any phone-test access I froze the final protocol (`final_experiment_freeze_v1.0_2026-12-21`) in `docs/final_experiment_protocol.md`: model/checkpoint identities, preprocessing, calibration temperatures, selective thresholds, dataset hashes and the statistical definitions. I confirmed the **seed policy `seed_averaged_metrics`**: all three seeds per model are reported individually and as mean ± sample SD; the primary estimand is the unweighted seed-averaged metric computed inside each bootstrap replicate with the same resample indices across seeds and models, with no probability ensemble. I also approved two secondary sensitivity analyses: a **specimen-cluster bootstrap** (50 specimens × 4 photos, resampling whole clusters) and **last-epoch checkpoints**.

The bootstrap conventions were fixed as B = 10,000, RNG seed 2026 and percentile 95% confidence intervals with linear interpolation. H1 resamples validation (229) and phone (200) independently; H2, H3b and H4 use paired bootstrap resampling over the 200 phone photos; H4 uses the boundary convention SA = 0 for a resample with no accepted photos and the degeneracy rule B0 ≥ 1% or observed coverage 0.

I built a guarded evaluation pipeline in `src/evaluation/` with two modes: a default validation-only dry-run and an explicitly authorised phone mode. Phone mode requires the exact mode flag, a user-supplied authorisation token supplied through an environment variable (never stored or logged) and an explicit `--seed-policy` argument. Guards reject phone paths in validation mode, symlinks and output overwrites. Before inference the pipeline verifies 18 frozen artifact SHA-256 values, the phone manifest hash, 200 per-file image hashes and `SHA256SUMS` 201/201, plus 12 checkpoint hashes. The validation dry-run passed (18/18 frozen artifacts, 33/33 checks per run, 27/27 CLIP reference checks, 16/16 bootstrap smoke checks) and confirmed deterministic preprocessing and identical outputs to the frozen validation artifacts.

I pinned the local evaluation environment in the requirements files: Python 3.12.9, torch 2.14.0, torchvision 0.29.0, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2 and matplotlib 3.10.7; the final evaluation ran on CPU with batch size 32.

## Final Phone-Test Evaluation and Verification (21 December 2026)

After all choices were frozen and the single evaluation was authorised, I executed the guarded phone-mode pipeline once. It verified the manifest SHA-256 (`3d2f8427…`), 200 per-file hashes, `SHA256SUMS` 201/201, 18 frozen artifacts and 12 checkpoints, and decoded all 200 images without error. No model, temperature, threshold, preprocessing or prompt was changed before or after the run, and E2 was not evaluated on phone data.

All six E0/E1 best checkpoints produced 200 predictions each (1,200 primary predictions; eight prediction CSVs including the two differing last-epoch checkpoints). Seed-averaged phone results (mean ± sample SD):

| Model | Accuracy | Macro-F1 | NLL | ECE15 | Brier |
|---|---:|---:|---:|---:|---:|
| E0 ScratchCNN | 0.1167 ± 0.0058 | **0.0649 ± 0.0082** | 2.7293 ± 0.1303 | 0.2245 ± 0.0300 | 0.9894 ± 0.0254 |
| E1 ResNet-18 | 0.4933 ± 0.0176 | **0.4219 ± 0.0289** | 1.3798 ± 0.0219 | 0.1941 ± 0.0304 | 0.6585 ± 0.0286 |

Per-seed phone Macro-F1 was 0.0618/0.0742/0.0586 for E0 and 0.4502/0.3924/0.4231 for E1. Confirmatory results:

- **H1 (domain drop):** E0 **0.5623** [0.4943, 0.6199] and E1 **0.5200** [0.4653, 0.5827]; both supported (all per-seed drops positive), so **H1 was fully supported**. Both models suffered severe domain degradation.
- **H2 (phone Macro-F1 difference, E1 − E0):** **+0.3570** [0.2943, 0.4116], supported; all three per-seed differences were positive (0.3884/0.3182/0.3645). The phone accuracy difference was +0.3767 [0.3017, 0.4500]. ResNet-18 substantially outperformed ScratchCNN on the phone test set. This test compares phone performance, not the difference between the two domain drops: the observed drop difference (0.0423) was not separately tested.
- **H3a:** unchanged from validation (conditional fit-consistency passed for all six runs).
- **H3b (transfer of frozen validation temperatures):** applying the frozen `T*` values unchanged worsened NLL, ECE15 and Brier in **all six runs**. Mean changes: E0 ΔNLL +0.4787 ± 0.0387, ΔECE15 +0.0985 ± 0.0073, ΔBrier +0.0798 ± 0.0046; E1 ΔNLL +0.3139 ± 0.1389, ΔECE15 +0.1090 ± 0.0207, ΔBrier +0.0819 ± 0.0282. Because all frozen temperatures were below 1, scaling sharpened the predictions, which was detrimental under the observed phone-domain shift. No temperature was refitted on phone data. This is a pre-registered **negative result**.
- **H4 (frozen selective threshold):** E0 was **inconclusive** (ΔSA 0.0279 [−0.0075, 0.0653]; mean coverage 0.473); E1 was **supported** (ΔSA 0.2399 [0.1669, 0.3142]) but mean coverage was only **0.353** (29.5–42.0%) versus the 80% validation target. Selective prediction improved accuracy among accepted E1 predictions, but the frozen validation threshold transferred poorly in terms of coverage and did not preserve the original 80% operating point. Secondary temperature-scaled confidence gave the same pattern (E0 inconclusive, E1 supported at 0.375 coverage).

For the secondary sensitivity analyses, the specimen-cluster bootstrap widened intervals but changed no decision (H1 E0 [0.4958, 0.6211], E1 [0.4581, 0.6120]; H2 [0.2708, 0.4168]; H4 E0 inconclusive, E1 [0.1500, 0.3189]). Last-epoch checkpoints left H1 unchanged for E0 (0.5623, identical weights) and gave 0.5243 [0.4688, 0.5866] for E1; last-epoch phone Macro-F1 differed only for `resnet18_seed1` (0.3790 vs best 0.3924) and `resnet18_seed2` (0.4012 vs best 0.4231). No conclusion changed.

Independent recomputation from the saved predictions matched all metrics, bootstrap results, sensitivity analyses and manifest checks: **55/55 checks PASS** (numeric tolerance 1e-6; maximum observed difference 3.08e-8 from float32 CSV round-tripping). The saved predictions, metrics, figures, verification report and analysis notebook 07 are in `predictions/` and `results/final_phone_evaluation/`.

## Error Analysis and Interpretation (21 December 2026)

The descriptive phone-test error analysis used saved predictions and manifest metadata only. **E0 ScratchCNN** collapsed close to chance (Macro-F1 0.0649 ± 0.0082; accuracy 0.1167 ± 0.0058), predicted mostly `onion` (386/600 evaluations across seeds), `potato` (105/600) and `carrot` (82/600), and never predicted apple, bell_pepper, orange or tomato. **E1 ResNet-18** retained partial skill (Macro-F1 0.4219 ± 0.0289; accuracy 0.4933 ± 0.0176) but never predicted apple (0/600), over-predicted lemon (159/600) and cucumber (150/600), and predicted carrot only twice in 600 evaluations. Its top confusions were carrot→cucumber 39/60, apple→lemon 36/60, banana→cucumber 32/60, orange→lemon 25/60, tomato→onion 25/60 and potato→lemon 24/60. E1 accuracy was lowest under lamp lighting (0.400), wood background (0.393) and side angle (0.393); these conditions are coupled by design, so the associations are descriptive and not causal. High-confidence errors (confidence ≥ 0.90) occurred only for E1 (3/15/10 errors across seeds), never for E0.

During scientific review I corrected several interpretations so the write-up matched the pre-registered evidence: I avoided claiming a statistically tested difference between domain drops, distinguished validation fit-consistency (H3a) from phone transfer (H3b), stated that worsening after frozen temperature scaling does not by itself prove universal baseline over-confidence, and made the selective-prediction coverage caveat explicit.

I also built the required **failure gallery** (`reports/failure_gallery.pdf`): 15 distinct misclassified phone photos from the primary E1 ResNet-18 seed-0 evaluation (all also misclassified by seeds 1 and 2), three examples per group — Lighting, Angle, Background, Look-alike class, and Label-error review. Each entry records image_id, true/predicted class, seed-0 confidence, specimen ID, lighting, background, angle, category, observed visual characteristics and a clearly separated plausible interpretation (hypothesis). Because lighting, background and angle are coupled, the categories are descriptive, not causal. I reviewed three ambiguous misclassifications for possible label error against the frozen annotation rules and found **no confirmed label error** (0); the recorded ground truth was retained. Source phone images were opened read-only and remained unchanged.

## Final Report, Presentation, Weights and Repository Publication (21 December 2026)

I wrote the two-page final report (`reports/final_project_report.pdf`), covering the research question, data, architectures, cross-entropy loss, system design, experiments, results with confidence intervals, error analysis, the calibration negative result, limitations and the required AI Use Statement as the final section. I prepared the five-slide defense presentation (editable `presentation/final_project_presentation.pptx` and PDF export), the one-cell/one-command inference demo (`notebooks/08_Inference_Demo.ipynb`, `src/inference_demo.py`; smoke-tested on the synthetic non-phone input `demo/synthetic_demo_input.png`), and the final README.

I published the six approved E0/E1 best checkpoints in the GitHub Release **`final-model-weights`** with `final_model_weights_manifest.json`, `SHA256SUMS` and `WEIGHTS_README.md`. I downloaded all nine release assets through their public URLs and verified that every SHA-256 hash and file size matched the frozen values. Checkpoints remain outside Git history; last-epoch checkpoints are not published.

I re-ran the safe test suites (127/127 evaluation-pipeline checks, 318/318 calibration checks, 70/70 training-pipeline checks; all synthetic fixtures, no phone-test access) and verified frozen artifact, checkpoint, prediction and phone-manifest integrity. The final README links every deliverable, explains reproduction and the inference demo, and distinguishes public artifacts from excluded local data.

## Repository and Reproducibility Improvements (21 December 2026)

In the final cleanup I moved internal working notes, handoff documents, preflight/backup audit reports and the Markdown duplicate of the failure gallery out of the public repository into local notes outside the repository, while retaining the failure gallery PDF as the public deliverable. I updated the README accordingly, fixed an outdated statement about the weights release, added the recommended notebook reading order, and checked all documentation links.

I preserved all three unit-test files (`tests/test_calibration.py`, `tests/test_training_pipeline.py`, `tests/test_evaluation_pipeline.py`); in particular, `test_calibration.py` tests calibration helpers with synthetic in-memory data and does not access phone images or evaluate the frozen test set. I did not rename or modify any notebook or notebook outputs.

Finally, I normalised the Git history so that every commit is authored and committed by my sole identity, `solnurs <nurs.azhidinova@gmail.com>`, preserving original commit dates, messages (apart from removing the automated `Co-Authored-By` trailers) and tree contents, and re-pointed the `test-set-lock` and `final-model-weights` tags to the rewritten commits. A full mirror backup of the pre-rewrite repository is stored outside the working repository.

---

## Key Git Commits

Hashes below refer to the rewritten history (original dates and messages preserved; `Co-Authored-By` trailers removed).

| Commit | Date (2026) | Message |
|---|---|---|
| `565f1ae` | 20 Dec | Set up minimal notebook-first project structure |
| `1a3a886` | 20 Dec | Freeze phone test set: 200 sanitized photos, manifest and hashes (tag `test-set-lock`) |
| `d8b21d2` | 20 Dec | Reduce epoch budget to 5 epochs for both models; archive stale-config runs |
| `d138d9f` | 20 Dec | Finalize calibration and selective prediction workflow |
| `8fc6d6e` | 21 Dec | Document exploratory CLIP (E2) validation evaluation and finalize public artifacts |
| `d9367dc` | 21 Dec | Add reproducible environment configurations |
| `48c2cb1` | 21 Dec | Add frozen protocol, guarded evaluation pipeline and provenance docs |
| `a11971a` | 21 Dec | Add guarded phone-test predictions, final results and domain-shift analysis |
| `a1ede74` | 21 Dec | Add failure gallery and one-command inference demo |
| `799f9d8` | 21 Dec | Finalize report with AI-use statement, presentation, README and release docs (tag `final-model-weights`) |

## Reproducibility Quick Reference

- **Frozen protocol:** `final_experiment_freeze_v1.0_2026-12-21` (`docs/final_experiment_protocol.md`); dataset version `train-693c32d1_val-4582ace7`.
- **Test set:** `data/test_phone/` (200 sanitized JPEGs, manifest, `SHA256SUMS`; tag `test-set-lock`).
- **Reported results:** `predictions/` (8 CSV files × 200 rows × 44 columns) and `results/final_phone_evaluation/` (`final_evaluation_results.json`, `phone_metrics.json`, `verification_report.json` 55/55 PASS); full narrative in `reports/final_phone_evaluation_report.md` and `reports/final_project_report.pdf`.
- **Weights:** GitHub Release `final-model-weights`; download and loading instructions in `docs/model_artifacts.md`.
- **Inference demo:** `python3 -m src.inference_demo --image demo/synthetic_demo_input.png --run-id resnet18_seed0 --top-k 5` (requires the downloaded E1 checkpoint at `experiments/runs/resnet18_seed0/best_model.pt`).
- **Tests:** `python3 tests/test_evaluation_pipeline.py` (127 checks), `python3 tests/test_calibration.py` (318 checks), `python3 tests/test_training_pipeline.py` (70 checks).
