# Final Experiment Protocol / Freeze (Stage 11)

**Protocol ID:** `final_experiment_freeze_v1.0_2026-12-21`
**Date:** 2026-12-21
**Status:** frozen model/calibration/selective identities. **Seed policy APPROVED: `seed_averaged_metrics`** (Stage 13A, 2026-12-21); last-epoch and specimen-cluster sensitivities APPROVED (secondary analyses). **Stage 13B (2026-12-21): the user explicitly authorized and the single guarded phone-test evaluation was executed once (status COMPLETED; see §10).** No model, temperature, threshold, preprocessing or prompt was changed; the frozen statistical definitions below are unchanged.
**Scope:** single guarded final evaluation on the frozen phone test set (`data/test_phone/`, 200 photographs, tag `test-set-lock`), and the validation-only dry-run that verifies the evaluation pipeline.

**Authoritative sources (not modified):** [`docs/hypothesis_preregistration.md`](hypothesis_preregistration.md) (v1.1), the assignment PDF (Option A), [`docs/clip_exploratory_protocol.md`](clip_exploratory_protocol.md) (v1.1), [`docs/preregistration_amendment_clip_2026-12-21.md`](preregistration_amendment_clip_2026-12-21.md) (v1.1), Stage 7 artifacts in `experiments/calibration/`, [`docs/model_artifacts.md`](model_artifacts.md), [`reports/validation_results_summary.md`](../reports/validation_results_summary.md).

> **Nothing in this document changes the preregistration.** It is a freeze record; the seed policy was approved on 2026-12-21 (Stage 13A) as an explicit confirmation of preregistration §9.2/§10.4. Any future amendment must be a separate, dated, approved document.

## 0. Approval record (Stage 13A, 2026-12-21)

| Item | Status |
|---|---|
| `SEED_POLICY_STATUS` | `approved` |
| `SEED_POLICY` | `seed_averaged_metrics` (approach A + C1) |
| Per-seed reporting + mean ± SD | approved |
| Seed-averaged primary estimand (unweighted mean of per-seed metrics) | approved |
| Paired bootstrap with identical resample indices across seeds/models | approved |
| Probability / confidence ensemble | not used |
| `LAST_EPOCH_SENSITIVITY` | `approved` (secondary analysis) |
| `SPECIMEN_CLUSTER_SENSITIVITY` | `approved` (secondary analysis) |
| `E2_PHONE_EVALUATION` | `not_approved` |
| `PHONE_TEST_ACCESS` | `not_authorized` at Stage 13A → `authorized_stage13b_2026-12-21` (single guarded evaluation executed; §10) |

This approval confirms the method already registered in preregistration §9.2/§10.4; it is **not** a new post-hoc policy. Approval of the seed policy and secondary analyses is **not** an authorization to access `data/test_phone/`.

---

## 1. Research question and fixed scope

**Research question:** *How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?*

- **Confirmatory models:** E0 ScratchCNN and E1 fine-tuned ResNet-18, seeds 0/1/2 (6 runs).
- **Primary metric:** Macro-F1 over the fixed 10-class label set `{0..9}` (`zero_division=0`).
- **Confirmatory hypotheses:** H1 (domain drop), H2 (E1 vs E0 on phone photos), H3a/H3b (temperature scaling), H4 (selective prediction) — exactly as pre-registered in `docs/hypothesis_preregistration.md` v1.1.
- **Exploratory:** E2 CLIP ViT-B/32 zero-shot (outside H1–H4; not part of the confirmatory phone-test evaluation; a phone-test evaluation of E2 would require a separate dated amendment).
- **Single final test evaluation:** the phone test set is evaluated once, after every model/temperature/threshold decision is frozen. No test signal is used for any choice.

---

## 2. Model identity (frozen)

### 2.1 Dataset and preprocessing

| Item | Frozen value |
|---|---|
| Dataset version | `train-693c32d1_val-4582ace7` |
| Web train / validation | 917 / 229 images; `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, validation fold 0 |
| Manifests | `data/manifests/train.csv` SHA-256 `693c32d1b4f2571b2b9f891156fa26039aa02db153757eb96a23baf0535f156f`; `data/manifests/val.csv` SHA-256 `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f`; `data/manifests/split_info.json` SHA-256 `74885f39a9d95f00e1f506d8847b3c549465ebe80adf8f8b3cbb87751e9743dc` |
| Phone test set | `data/test_phone/`: 200 photos = 10 classes × 20; 5 specimens per class × 4 lighting conditions; manifest SHA-256 `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`; freeze commit `8a4e26329ac746583fa85641ecec1643b6148b10`, tag `test-set-lock` |
| E0/E1 preprocessing (`letterbox224_imagenet_v1`) | `src/data.py::build_eval_transform()`: RGB → `LetterboxResize(224)` (long side 224, LANCZOS, center-pad fill 0) → `ToTensor()` → ImageNet normalize mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Canonical class mapping | 0 apple, 1 banana, 2 bell_pepper, 3 carrot, 4 cucumber, 5 lemon, 6 onion, 7 orange, 8 potato, 9 tomato |

### 2.2 E0 — ScratchCNN (confirmatory)

- **Architecture:** 4 conv blocks (Conv3×3 → BatchNorm → ReLU → MaxPool2) with channels 3 → 32 → 64 → 128 → 256 → Global Average Pooling → Dropout 0.3 → `Linear(256 → 10)`; random initialisation; **391,466 parameters** (`src/models.py::ScratchCNN`).
- **Approved configuration:** 5 epochs, AdamW (lr 1e-3, betas (0.9, 0.999), eps 1e-8, weight decay 1e-4), batch 32, CrossEntropyLoss, CosineAnnealingLR (T_max 5, eta_min 1e-6), FP32, no AMP, no early stopping; config hash `359bd07ba00255f51d685b41ea0c2c8533c9eb2338d790fd136f14d7ad99b177`.
- **Checkpoints (selected by highest validation Macro-F1; tie → lower validation NLL → earlier epoch):**

| Run | Seed | Best epoch | Checkpoint path (relative) | Size (bytes) | SHA-256 |
|---|---:|---:|---|---:|---|
| `scratchcnn_seed0` | 0 | 5 | `experiments/runs/scratchcnn_seed0/best_model.pt` | 1,579,893 | `9e57d91bb1ae8e2378ab5dda056d1b5a44bb7a113bdb5c762160f5e6f615437b` |
| `scratchcnn_seed1` | 1 | 5 | `experiments/runs/scratchcnn_seed1/best_model.pt` | 1,579,893 | `38acdb5476bbd072d11b617c7b67e484937d5d2c5099c7116c3cf4a25b9071a9` |
| `scratchcnn_seed2` | 2 | 5 | `experiments/runs/scratchcnn_seed2/best_model.pt` | 1,579,893 | `9eab11c22c34ac9d63c563180eb10568cb6f5713928b23d1aa514afb86be3f48` |

- **Last-epoch checkpoints** (for the pre-registered selection-optimism sensitivity analysis only): `last_checkpoint.pt` SHA-256 `ca7a8dab90bf46b3cc6a1b80427c8c4891e875a62247707907860b5f8341546f`, `d3b974ae487fae8550870dc32939732c72121332e4e283fba8affbe3b533a0fb`, `51eaf208e610165aa3321dce7b5a1b71e6ba38139b524198a7c4537c80f23d84` (seeds 0/1/2; completed epoch 5).

### 2.3 E1 — Fine-tuned ResNet-18 (confirmatory)

- **Architecture:** torchvision ResNet-18 with ImageNet-1K V1 pretrained initialisation, `fc = Linear(512 → 10)`, full fine-tuning (all layers trainable); **11,181,642 parameters** (`src/models.py::build_resnet18`).
- **Approved configuration:** 5 epochs, AdamW (lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 1e-4), batch 32, CrossEntropyLoss, CosineAnnealingLR (T_max 5, eta_min 1e-6), FP32, no AMP, no early stopping; config hash `06750ebadb6c5b6de1291e1faf6a9bfb05364d9091b6c973c729164e9ec2e4c8`.
- **Checkpoints:**

| Run | Seed | Best epoch | Checkpoint path (relative) | Size (bytes) | SHA-256 |
|---|---:|---:|---|---:|---|
| `resnet18_seed0` | 0 | 5 | `experiments/runs/resnet18_seed0/best_model.pt` | 44,808,075 | `bcee607893aa925dfa4efcba1e416368dd54d2b0ee936a7d582e3a907263a4d5` |
| `resnet18_seed1` | 1 | 4 | `experiments/runs/resnet18_seed1/best_model.pt` | 44,808,075 | `3cf4974a6878b594b54565e07fa068d2ada0bf5b184edb5c7a16cbf676c1f480` |
| `resnet18_seed2` | 2 | 4 | `experiments/runs/resnet18_seed2/best_model.pt` | 44,808,075 | `589722f376a263d6908e868f88647a0f05d7c09f240d6ff73a92f3c2f2f8a623` |

- **Last-epoch checkpoints:** SHA-256 `8e4d9b7bb64b9479570d632bc6ed7634e1bf1fbceeea9b08c68d7c7430dba38b`, `e2b6d51a97f0c9c7a4dc9c4d9afa619314b2ee6172ce04831933762b80d4a0fd`, `3d01aabceb9936252a276f5946fd9c156cbea5390eac34835561dd9b89d195f4` (seeds 0/1/2; completed epoch 5).
- **Excluded:** `experiments/runs_archive/scratchcnn_seed0__oldcfg-d23da6c1__20261220T120642Z/` (obsolete 30-epoch configuration; never used).
- **Sandbox note:** the archived run is the only old-configuration artefact; all six current best checkpoints and their metadata were verified in Stage 9.8 and again in the Stage 12 validation dry-run.

### 2.4 E2 — CLIP ViT-B/32 (exploratory, outside H1–H4)

| Item | Frozen value |
|---|---|
| Status | **Exploratory** — zero-shot, no fine-tuning; separate dated amendment (`prereg_amendment_2026-12-21_clip_e2`); does not replace E0/E1 and is not part of H1–H4 |
| Model identifier | `openai/clip-vit-base-patch32` (CLIP ViT-B/32, OpenAI CLIP pretrained weights) |
| Pinned Hub revision | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Weight file | `pytorch_model.bin`, 605,247,071 bytes, SHA-256 `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` |
| Prompt template | `a photo of a {class}`; 10 fixed prompts in class order (`a photo of an apple`, …, `a photo of a bell pepper`, …, `a photo of a tomato`); no ensembling/tuning; prompt-list SHA-256 `edff5ead5a1499f6d73e273ade5291e2419624cc073fa315a5133c98a89b7778` |
| Preprocessing (`clip_official_vit_b32_224_v1`) | Official CLIP processor: RGB; resize shortest edge 224 bicubic (`resample=3`); center crop 224×224; rescale 1/255; mean `(0.48145466, 0.4578275, 0.40821073)`, std `(0.26862954, 0.26130258, 0.27577711)`; tokenizer max length 77 |
| Logit scaling | `logits = cosine_similarity × exp(model.logit_scale)`; raw `model.logit_scale = 4.605170249938965`; `exp = 100.00000639508755` |
| Canonical class names | Same 10 classes as §2.1 (`bell_pepper → "bell pepper"` in prompts) |
| Frozen artifacts | `experiments/clip/{config.json, val_predictions.csv, metrics.json, confusion_matrix.png, run_metadata.json}`; SHA-256 `03a10b0d…`, `446825a5…`, `ef181c07…`, `2fb1cc52…`, `cb2d1049…` (`config.json` `03a10b0db5beca9ac497fdbfd378cd1456ff82a18ffb9274835cbe550a0dd7f4`, `val_predictions.csv` `446825a532860a2d1ab438271a6aa46c879f5603e30ec1000d4b3063d2ee3228`, `metrics.json` `ef181c076d5b11715866cdfcc02edded749d8cde82138e6d18152e87a62cd30b`) |
| Web-validation results | Accuracy 0.947598, Macro Precision 0.947184, Macro Recall 0.946506, Macro-F1 0.945563, exploratory NLL 0.203895 |
| Calibration / selective prediction | **Not applied to E2** (per protocol). Softmax outputs are not treated as calibrated probabilities. |
| Phone-test evaluation | **Not authorized / not planned** in the confirmatory pipeline; would require a separate dated amendment. |

CLIP weights are never loaded or downloaded by the confirmatory evaluation pipeline; the pipeline only verifies the frozen E2 artifacts (27 checks in the dry-run).

---

## 3. Calibration freeze (Stage 7 artifacts, unchanged)

- **Method:** one scalar temperature `T*` per (model, seed): `p_T(y|x) = softmax(z / T)`, fitted on the **229 web validation images only** by minimising validation NLL (natural log): bounded scalar optimisation on `log T ∈ [log 0.05, log 50]`, start `T = 1`, tolerance 1e-8, verified against a dense grid of 10,000 log-spaced temperatures in `[0.01, 100]`. `T*` is never fitted on phone data and must not be refitted.
- **Metric definitions (frozen):** NLL = mean `−ln p(y_true)`; ECE15 = `Σ_b (n_b/N)·|acc_b − conf_b|` with 15 equal-width bins on `[0,1]` (edges `linspace(0,1,16)`, value on an interior edge → upper bin, `1.0` → last bin, empty bins skipped); multiclass Brier = mean `Σ_c (p_c − 1[y=c])²`; secondary ECE10/ECE20 for sensitivity. Accuracy/Macro-F1 must be identical before/after (temperature preserves `argmax`).

| Run | T* | NLL before → after | ECE15 before → after | Brier before → after | H3a classification | ECE classification |
|---|---:|---|---|---|---|---|
| `scratchcnn_seed0` | 0.6729226280003385 | 1.110046 → 1.044086 | 0.148267 → 0.039190 | 0.515560 → 0.481502 | conditional fit-consistency check passed | improved |
| `scratchcnn_seed1` | 0.6700061488959363 | 1.160898 → 1.094692 | 0.141048 → 0.062568 | 0.539624 → 0.505990 | conditional fit-consistency check passed | no detectable change |
| `scratchcnn_seed2` | 0.7137512088061223 | 1.133642 → 1.086966 | 0.161215 → 0.076916 | 0.530559 → 0.501987 | conditional fit-consistency check passed | improved |
| `resnet18_seed0` | 0.653270272849104 | 0.205859 → 0.174195 | 0.053093 → 0.041168 | 0.095641 → 0.088621 | conditional fit-consistency check passed | no detectable change |
| `resnet18_seed1` | 0.6032595109445771 | 0.205921 → 0.165624 | 0.061602 → 0.040250 | 0.094651 → 0.090063 | conditional fit-consistency check passed | improved |
| `resnet18_seed2` | 0.738270073748601 | 0.217898 → 0.197835 | 0.057603 → 0.023068 | 0.098384 → 0.094130 | conditional fit-consistency check passed | improved |

- **Baseline validation metrics (unchanged by scaling):** E0 Accuracy 0.633188 ± 0.0200, Macro-F1 0.627145 ± 0.0242, NLL 1.134862 ± 0.0254; E1 Accuracy 0.940320 ± 0.0025, Macro-F1 0.941876 ± 0.0025, NLL 0.209893 ± 0.0069 (mean ± sample SD over 3 seeds).
- **H3a** is a **conditional fit-consistency check** on validation (B = 10,000, seed 2026, paired bootstrap with `T*` fixed), not a generalisation CI. **H3b** (phone transfer of frozen `T*`) is pending the single guarded evaluation.
- **Frozen calibration artifact SHA-256:**

| File | SHA-256 |
|---|---|
| `experiments/calibration/decisions.json` | `4740916314dde02050cac5d36527325427e4f759c767e4fa71aacb7027a09b84` |
| `experiments/calibration/temperatures.json` | `ac712ef7bd0e4c845598a84677106efcefc175757f568aba061a3ef9aa0e2e18` |
| `experiments/calibration/thresholds.json` | `2a02f1bcea71dce2be77bcc921d5f36b4c1830059d290af3431d7d33197cb404` |
| `experiments/calibration/calibration_metrics.csv` | `da83ff11f5d1616f9ad40282960ba4429f5fe3cf381c443a5afa12e659000473` |
| `experiments/calibration/selective_metrics.csv` | `b4c70fd99c5e1813ab4c315da68cf14b79ce5d93eb7e438c1515258f39d87a90` |
| `experiments/calibration/reliability_data.csv` | `92d1d87e5b002397e2503f1bac8699e0b4b03f8df7e20eb84a158ccd2ed16bd6` |
| `experiments/calibration/audit_report.json` | `f0b36fdd571cb583681421d79f11e436ce4637d3030a1b7dc1c5c4d1a3647b1a` |

The canonical path is `experiments/calibration/decisions.json` (preregistration text mentions `results/decisions.json`; relocation is a documented path-only decision — no duplicate file is created). Stage 7 audit: 57/57 PASS, `phone_test_used = false`.

---

## 4. Selective-prediction freeze

- **Primary confidence:** uncalibrated maximum softmax probability `s(x) = max_c p(y=c|x)` at `T = 1`. Secondary sensitivity: temperature-scaled `s_T(x) = max_c softmax(z/T*)` with its own frozen secondary threshold.
- **Threshold rule (fixed, validation-only):** per (model, seed), `τ = numpy.percentile(validation confidence, 20, method="linear")` → target validation coverage **0.80**.
- **Acceptance rule:** accept if `confidence ≥ τ` (ties accepted). Achieved validation coverage: **183/229 = 0.799127** for all six runs; 0 ties at τ.
- **Frozen thresholds (primary τ / secondary τ):** `scratchcnn_seed0` 0.33247424103387635 / 0.422075882467843; `scratchcnn_seed1` 0.33403430208152946 / 0.43455496190537535; `scratchcnn_seed2` 0.33515607535522657 / 0.41155765477538553; `resnet18_seed0` 0.8319458538875524 / 0.9518602113427826; `resnet18_seed1` 0.7820319920512446 / 0.9407524516811585; `resnet18_seed2` 0.8193350491570327 / 0.9189140814516373.
- **Frozen validation operating points:** see `experiments/calibration/selective_metrics.csv` (primary rows: selective accuracy 0.699454 / 0.693989 / 0.699454 for E0; 0.989071 / 1.000000 / 0.983607 for E1). These are descriptive validation statistics only; **H4 is not confirmed on validation**.
- **Frozen artifacts:** `experiments/calibration/thresholds.json` (`2a02f1bc…`), `decisions.json` (`47409163…`), `selective_metrics.csv` (`b4c70fd9…`). **Do not refit or tune τ.**

---

## 5. Confirmatory vs exploratory classification

| Status | Content |
|---|---|
| **Confirmatory** | E0 ScratchCNN vs E1 ResNet-18; H1, H2, H3a, H3b, H4; primary metric Macro-F1; pre-registered bootstrap procedures, decision rules, single final phone-test evaluation. |
| **Exploratory** | E2 CLIP ViT-B/32 zero-shot (separate amendment, outside H1–H4); all Stage 6/10 validation-only analyses; failure-gallery / error-cause analysis; any analysis added after seeing results (must be labelled exploratory); probability-averaged seed ensembles (if ever done) are NOT pre-registered. |
| **Forbidden** | Changing hypotheses, decision rules, thresholds, temperatures, prompts, models, preprocessing or class order after viewing phone-test data; adding a seed or dropping a seed; refitting `T*`/`τ` on phone data; using phone-test data for any selection. |

---

## 6. Seed policy — APPROVED (Stage 13A, 2026-12-21)

**Conflict / open-point record.** Preregistration §9.2 already specifies seed handling: *"Every main metric is reported per seed and as mean ± SD across seeds 0, 1, 2. The primary CI is computed from the seed-averaged estimand inside each bootstrap iteration, with the same resampled photo indices used for all seeds. Seed-averaged quantities are unweighted means of the three per-seed metrics."* The project handoff (§14.2) nevertheless marked the seed policy as `[OPEN]` because the user required it to be explicitly confirmed before the final evaluation. There is no mathematical contradiction between the two documents: the preregistration defines the method; the handoff recorded that the method had not yet been explicitly confirmed. **Resolution (Stage 13A, 2026-12-21):** the user explicitly approved the preregistered approach A + C1 (`seed_averaged_metrics`) and the secondary analyses; the policy is no longer `[OPEN]`. This is a confirmation of the existing preregistration, not a post-hoc policy change.

### 6.1 Candidate approaches

| Approach | Description | Consistency with preregistration | Interpretation | Checkpoints / paired bootstrap / domain drop |
|---|---|---|---|---|
| **A. Per-seed evaluation (reporting layer)** | Evaluate all 3 E0 seeds and all 3 E1 seeds; report every metric per seed plus mean ± SD. | **Consistent** with §9.2 reporting requirement; by itself it does not define the primary CI (if a verdict used per-seed CIs, it would deviate from §9.2). | Transparent; shows seed variability (SD, min–max, sign agreement). | Uses all six frozen seed-matched best checkpoints. Per-seed paired bootstrap is valid with the same photo indices; per-seed domain drop uses independent validation/phone resamples. |
| **B. Primary-checkpoint policy** | Pick one checkpoint per model using a validation-only rule (e.g. seed 0, or the seed with the highest validation Macro-F1) and run the paired bootstrap on those two checkpoints. | **Inconsistent** with §9.2 (seed-averaged estimand over three seeds; 3 seeds required). | Discards seeds; choosing the best validation seed adds selection optimism; arbitrary fixed-seed choice ignores the other two runs. | Uses a subset of existing checkpoints; paired bootstrap works, but the estimand changes from the pre-registered one. |
| **C. Multi-seed aggregation** | (C1) **Metric-level**: in every bootstrap replicate recompute each seed's metric on the same resample and average the three metrics (unweighted mean). (C2) **Probability-level**: average probabilities/confidences or majority-vote predictions across seeds into an ensemble and evaluate the ensemble. | **C1 = exactly §5, §9.2, §10.4** (preregistered). **C2 is NOT preregistered**: it defines a new ensemble model; frozen per-seed `T*`/`τ` do not apply; would need a new amendment and new calibration/threshold decisions. | C1 preserves the meaning of the seed mean, keeps per-seed reporting, and captures only validation/test sampling uncertainty (seed SD reported separately). C2 changes the system being evaluated and cannot reuse the frozen per-seed calibration/selective decisions. | C1 uses the six best checkpoints; same resampled indices across seeds (and across both models for H2/H4); H1 independent validation/phone resamples shared across seeds. C2 would require new ensemble calibration/thresholds and a separate protocol. |

### 6.2 Approved policy

**Approved policy (2026-12-21): A + C1 — `seed_averaged_metrics`** (per-seed reporting plus the preregistered seed-averaged metric estimand):

1. Evaluate all six verified best checkpoints (`E0` seeds 0/1/2, `E1` seeds 0/1/2) in the single guarded phone-test evaluation.
2. Report every main metric **per seed** and as **mean ± SD** across seeds 0–2.
3. For the primary confirmatory CIs (H1, H2, H4), compute each seed's metric on the resample and take the **unweighted mean over the three seeds inside each bootstrap iteration**, using the same resampled indices for all seeds (and for both models in H2/H4). H3b is reported per seed with paired CIs and mean ± SD of the deltas.
4. Do **not** aggregate probabilities, confidences or votes across seeds (no ensemble; not pre-registered; frozen per-seed `T*`/`τ` would not apply).
5. Secondary seed-heterogeneity analysis (per-seed Δ, sign agreement) is reported as in §5 of the preregistration and does not override the primary rule.
6. Seed-averaged quantities are unweighted means of the three per-seed metrics; no seed is dropped or reweighted.

**Pipeline status:** `protocol.SEED_POLICY_STATUS = "approved"` and `protocol.SEED_POLICY = "seed_averaged_metrics"` (Stage 13A). The evaluation pipeline still does **not** apply a default silently: `phone_final_evaluation` mode requires `--seed-policy seed_averaged_metrics` to be passed explicitly (see `docs/evaluation_pipeline.md`). This explicit flag is an operational guard, not an outstanding approval.

### 6.3 Exact formulas (seed policy A + C1)

Let runs be `r = (m, s)`, `m ∈ {E0, E1}`, `s ∈ {0,1,2}`; `M_r` = Macro-F1 on the evaluated set; `ŷ_{r,i}` and `y_i` the prediction/label for image `i`.

- Validation per-seed: `F_{r}^{val} = MacroF1({y_i, ŷ_{r,i}}_{i=1..229})`.
- Phone per-seed: `F_{r}^{ph} = MacroF1({y_i, ŷ_{r,i}}_{i=1..200})`.
- **H1 (per model):** `D_{m,s} = F_{m,s}^{val} − F_{m,s}^{ph}`, `D̄_m = (1/3) Σ_s D_{m,s}`.
- **H2:** `Δ_s = F_{E1,s}^{ph} − F_{E0,s}^{ph}`, `Δ̄ = (1/3) Σ_s Δ_s`.
- **H4 (per model):** `Δ_{SA,m,s} = SA_{m,s}(τ_{m,s}) − FA_{m,s}`, `Δ̄_{SA,m} = (1/3) Σ_s Δ_{SA,m,s}`, where `SA = mean_{i∈A}(1[ŷ_i=y_i])`, `A = {i : s_i ≥ τ}`, `FA = mean_i 1[ŷ_i=y_i]`; in bootstrap replicates if `|A^(b)|=0` then `SA^(b) := 0` (boundary convention; no iteration dropped).
- **Seed-averaged replicate (H1/H2/H4):** `θ̄^(b) = (1/3) Σ_s θ_s^(b)` on the same resample indices `I^(b)` for all seeds.
- **CI:** 2.5th and 97.5th percentiles of `{θ̄^(b)}_{b=1}^{10000}` with `numpy.percentile(..., method="linear")`.

### 6.4 Bootstrap pseudocode (pre-registered procedures)

```
B = 10000; seed = 2026; rng = numpy.random.default_rng(2026)
# Fixed label set 0..9; F1_c = 0 when 2TP_c + FP_c + FN_c = 0 (zero_division=0)

# H1 — independent bootstrap (per model m)
idx_val   = rng.integers(0, 229, size=(B, 229))
idx_phone = rng.integers(0, 200, size=(B, 200))     # drawn independently; never paired
for b in 1..B:
    for s in 0..2:
        v = MacroF1 on validation resample idx_val[b]   for run (m,s)
        p = MacroF1 on phone resample      idx_phone[b] for run (m,s)
        D_s[b] = v - p
    Db[b] = mean_s D_s[b]
CI = percentile([2.5, 97.5], Db, method="linear")

# H2 — paired bootstrap over phone photos (same indices for both models and all seeds)
idx = rng.integers(0, 200, size=(B, 200))
for b in 1..B:
    for s in 0..2:
        d_s = MacroF1(E1,s, idx[b]) - MacroF1(E0,s, idx[b])
    Db[b] = mean_s d_s
CI = percentile([2.5, 97.5], Db, method="linear")

# H3b — paired bootstrap over phone photos, frozen T* held fixed (per run)
idx = rng.integers(0, 200, size=(B, 200))
for b in 1..B:
    for each metric X in {NLL, ECE15, Brier}:
        Xb[b] = X(probs_after, resample idx[b]) - X(probs_before, resample idx[b])
CI = percentile([2.5, 97.5], Xb, method="linear")

# H4 — paired bootstrap over phone photos, frozen tau held fixed (per model m)
idx = rng.integers(0, 200, size=(B, 200))
for b in 1..B:
    for s in 0..2:
        A = {i in idx[b] : confidence[m,s,i] >= tau[m,s]}
        SA = 0 if |A| = 0 else mean_{i in A} 1[yhat_i = y_i]
        FA = mean_{i in idx[b]} 1[yhat_i = y_i]
        delta_s = SA - FA
    Db[b] = mean_s delta_s
CI = percentile([2.5, 97.5], Db, method="linear")
B0 = count_b(|A^(b)| = 0) per seed; degeneracy if B0/B >= 0.01 for any seed or observed coverage = 0
```

**Secondary sensitivity — specimen-cluster bootstrap (preregistration §10.5):** resample the 50 specimen clusters (5 per class × 4 photos each) with replacement, include all 4 photos of each selected specimen, same cluster indices for both models and all seeds in paired analyses, validation side unchanged/independent for H1. The primary method remains the photo-level bootstrap. The implementation requires equal-size clusters (the frozen phone design is 50 × 4).

### 6.5 Resolved in Stage 13A / remaining open items

1. **Seed policy — APPROVED (2026-12-21):** `seed_averaged_metrics` (approach A + C1); status `approved`. This confirms preregistration §9.2/§10.4.
2. **Last-epoch sensitivity — APPROVED (2026-12-21):** `LAST_EPOCH_SENSITIVITY = approved` (secondary). Implementation: the same validation/phone protocol and independent bootstrap with the last-epoch (epoch 5) checkpoints; for runs whose `last_checkpoint.pt` model state_dict is identical to `best_model.pt` (`scratchcnn_seed0/1/2`, `resnet18_seed0`; best epoch = 5) the best predictions are reused and recorded as identical; for `resnet18_seed1/2` (best epoch 4) the last-epoch checkpoints are evaluated separately. Last-epoch validation Macro-F1 reproduces `history.csv` epoch 5 for all six runs (verified in Stage 13A on web validation only).
3. **Specimen-cluster sensitivity — APPROVED (2026-12-21):** `SPECIMEN_CLUSTER_SENSITIVITY = approved` (secondary; 50 specimen clusters × 4 photos, cluster expansion verified on synthetic data; does not replace the photo-level primary bootstrap).
4. **E2 phone evaluation — NOT APPROVED:** `E2_PHONE_EVALUATION = not_approved`; remains exploratory; any phone evaluation would require a separate dated amendment and its own protocol.
5. **Phone-test access — AUTHORIZED AND EXECUTED ONCE (Stage 13B):** `PHONE_TEST_ACCESS = not_authorized` at Stage 13A; the user explicitly authorized the single guarded evaluation in Stage 13B (2026-12-21) and it was executed once (see §10). The guard mechanisms remain in force for any future run.
6. **Still open (non-statistical):** final storage decision for the single-evaluation outputs (`predictions/` + `results/final_phone_evaluation/`) and whether the validation-only dry-run artifacts in `results/dry_run_validation/` are committed or kept local; checkpoint backup/Release is still pending (§9 of `docs/model_artifacts.md`; no independent backup found in Stage 13A).

---

## 7. Statistical protocol summary (confirmatory)

| Hypothesis | Estimand | Primary metric | Resampling | CI | Decision rule |
|---|---|---|---|---|---|
| **H1** (both models) | `D̄_m = (1/3)Σ_s [MacroF1_val(m,s) − MacroF1_phone(m,s)]` | Macro-F1 | **Independent** bootstrap: validation (n=229) and phone (n=200) resampled independently; same index matrices across seeds and models; B=10,000, seed 2026 | Percentile 2.5/97.5 linear | Supported for m if `D̄_m > 0` and CI lower > 0; contrary if CI upper < 0; else inconclusive. H1 fully supported if both, partially if exactly one, not supported otherwise. |
| **H2** | `Δ̄ = (1/3)Σ_s [MacroF1_phone(E1,s) − MacroF1_phone(E0,s)]` | Macro-F1 | **Paired** bootstrap over 200 phone photos; same indices for both models and all seeds; B=10,000, seed 2026 | Percentile | Supported if `Δ̄ > 0` and CI lower > 0; contrary if CI upper < 0; else inconclusive (solely from this rule; seed heterogeneity is descriptive). |
| **H3a** (already executed) | `NLL_after − NLL_before` on validation, `T*` fixed | NLL, ECE15 | Paired bootstrap over 229 validation images (B=10,000, seed 2026) | Percentile, **conditional fit-consistency** (not a generalisation CI) | CI upper < 0 and `T*` not ≈ 1; ECE improved / no detectable change / worsened. |
| **H3b** | `X_after − X_before` on phone with **frozen `T*`**, `X ∈ {NLL, ECE15, Brier, accuracy}` | NLL, ECE15, Brier (accuracy invariant) | Paired bootstrap over 200 phone photos; same indices before/after; B=10,000, seed 2026; per seed + mean ± SD | Percentile | Descriptive: **improved** if CI upper < 0; **worsened** if CI lower > 0; **no detectable change** if CI includes 0 (NLL/ECE/Brier, lower is better). |
| **H4** | `Δ̄_SA,m = (1/3)Σ_s [SA_{m,s}(τ_{m,s}) − FA_{m,s}]` | Accuracy | Paired bootstrap over 200 phone photos; same indices for both models and all seeds; τ frozen; B=10,000, seed 2026; boundary `SA=0` if `|A|=0` | Percentile | Supported if `Δ̄_SA,m > 0` and CI lower > 0; contrary if CI upper < 0; else inconclusive; **degeneracy rule:** if `B0 ≥ 1%` of iterations for any seed or observed coverage 0 → *not estimable / inconclusive at τ (degenerate coverage)*. Coverage always reported. |

**Metrics receiving CIs (and their resampling unit):**

- Macro-F1 (H1, H2), accuracy (H4; secondary H2 accuracy difference), per-class F1 differences (descriptive H2), NLL/ECE15/Brier/accuracy deltas (H3b) — all on the phone photos (unit = photo), paired within the same phone set; H1 uses validation images (229) and phone photos (200) independently.
- Validation-only Stage 7 CIs (H3a) are already frozen; they are not recomputed.
- No CI is defined for: E2 (exploratory; descriptive only), confusion matrices, reliability bins, per-seed descriptive summaries beyond the specified per-seed CIs, or unregistered analyses.
- **Reproducibility parameters:** `B = 10,000`; RNG `numpy.random.default_rng(2026)`; percentile `[2.5, 97.5]` with `method="linear"`; fixed label set 0..9 with `zero_division=0` for Macro-F1 (absent class → F1=0); two independent matrices for H1 (validation drawn first, then phone from the same RNG stream); one paired matrix per procedure otherwise; resamples are not stratified; no iteration is dropped; bootstrap percentile intervals are approximate (no BCa).

**Primary disagreement/heterogeneity:** H2 seed heterogeneity (per-seed Δ, sign agreement, number of seeds with per-seed CI lower > 0) is reported descriptively and never modifies the primary verdict.

---

## 8. Evaluation rules (single guarded final evaluation)

1. **Preconditions:** all identities in §2–§4 verified (SHA-256 of manifests, calibration/selective artifacts, E2 artifacts, E0/E1 checkpoints); seed policy explicitly approved; phone-test integrity verified (`git diff --quiet test-set-lock -- data/test_phone` → identical; `SHA256SUMS` 201/201; manifest SHA-256 `3d2f8427…`); no prior phone-test evaluation outputs exist (`predictions/` and `results/final_phone_evaluation/` empty/absent).
2. **Authorization:** `--mode phone_final_evaluation` + `--i-authorize-phone-final-evaluation` + a non-empty user-supplied `DSSC_PHONE_EVAL_AUTHORIZATION` environment token + explicit `--seed-policy`. Any missing piece → fail closed, no dataset access.
3. **Inference:** frozen checkpoints, frozen preprocessing (`letterbox224_imagenet_v1`), deterministic `model.eval()` + `torch.inference_mode()`, fixed batch/order, no augmentation, no test-time tuning. The pipeline checks finite values, shapes, label range, probability simplex, `argmax` consistency, temperature invariance and threshold consistency.
4. **Outputs:** prediction CSVs with full provenance (image_id, labels, logits, probabilities, calibrated probabilities/confidence, accepted flag, model/seed/epoch, temperature, τ, dataset version, checkpoint SHA-256, preprocessing ID) in `predictions/`; metrics/H1–H4 results and metadata in `results/final_phone_evaluation/`. No overwriting, no rerun with altered settings.
5. **After the run:** no model, temperature, threshold or prompt is changed; every reported phone-test number must be derivable from the saved predictions; any failure stops the evaluation and is documented before any result is reported; the test set is never modified.
6. **Incident rule:** if any integrity check fails or unintended test access occurs, stop and record the incident before publishing results.

---

## 9. Known limitations (carried from preregistration)

- Small samples: validation 229 (19–32 per class), phone 200 (20 per class); percentile CIs are approximate.
- Validation selection optimism: checkpoints, `T*` and `τ` were all chosen on validation; the domain drop may be overestimated; the last-epoch sensitivity addresses part of this.
- Non-independent phone photos (50 specimens × 4 lighting conditions; lighting/background/angle coupled) — photo-level bootstrap is the assignment-mandated primary; specimen-cluster bootstrap is secondary.
- Multi-factor domain shift (web→phone, framing, lighting, background, angle, device processing) — total effect, not causal attribution.
- Source–class confounding in the web dataset.
- Three seeds give a crude estimate of training variability; primary CIs cover only validation/test sampling uncertainty, not seed variability.
- H3a is a conditional fit-consistency check, not a generalisation CI; ECE is bin/sample dependent and not a proper scoring rule; a single temperature cannot fix class-/input-dependent miscalibration.
- H4 may fail under shift (negative result is acceptable).
- E2 is exploratory, uses a different paradigm/preprocessing and was not calibrated; no E2 phone-test evaluation is planned without a separate amendment.
- E0/E1 checkpoints currently exist only on this machine (`docs/model_artifacts.md`); a backup/Release is recommended before the final evaluation.

---

*This document freezes model, calibration and threshold identities. The seed policy and secondary analyses were approved on 2026-12-21 (Stage 13A). The single guarded phone-test evaluation was explicitly authorized and executed once on 2026-12-21 (Stage 13B; §10). The frozen statistical definitions were not modified.*

---

## 10. Execution record — Stage 13B single guarded phone-test evaluation (2026-12-21)

- **Authorization:** explicit user authorization for the first and final confirmatory phone-test evaluation (E0/E1 best checkpoints, last-epoch sensitivity, specimen-cluster sensitivity, frozen protocol outputs only; E2 not authorized). Executed once through `src/evaluation/run_evaluation.py` in `phone_final_evaluation` mode with the explicit flag, a user-supplied environment token (not stored/logged) and `--seed-policy seed_averaged_metrics`, `--include-last-epoch-sensitivity`, `--device cpu --batch-size 32`. Status: **COMPLETED**.
- **Data integrity:** phone manifest SHA-256 `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`; 200/200 per-file `sanitized_sha256` verified; `SHA256SUMS` 201/201 OK; 18/18 frozen artifacts verified; 12/12 checkpoint hashes verified; all 200 images decoded successfully.
- **Predictions:** 6 primary runs × 200 = 1,200 predictions (`predictions/<run_id>.csv`); last-epoch sensitivity evaluated separately only for `resnet18_seed1/2` (200 each; the other 4 runs have identical weights to best and reuse best predictions). Independent verification: **55/55 checks PASS** (`results/final_phone_evaluation/verification_report.json`).
- **Results (frozen protocol unchanged; post-selection bias avoided):**
  - **H1 domain drop (Macro-F1):** E0 `0.5623` [0.4943, 0.6199], E1 `0.5200` [0.4653, 0.5827] — **H1 fully supported**.
  - **H2 E1 − E0 (phone Macro-F1):** `0.3570` [0.2943, 0.4116] — **supported** (all 3 seeds positive).
  - **H3a (validation):** unchanged from Stage 7 (passed all 6 runs). **H3b (phone transfer of frozen T*):** NLL, ECE15 and Brier **worsened for all 6 runs** (descriptive negative result).
  - **H4 selective gain (frozen τ):** E0 `0.0279` [−0.0075, 0.0653] — **inconclusive** (coverage 0.473); E1 `0.2399` [0.1669, 0.3142] — **supported**, but coverage collapsed to `0.353` (29.5–42.0% vs 80% target; reported with the coverage caveat).
  - **Sensitivities:** specimen-cluster bootstrap widens CIs, no decision changes; last-epoch sensitivity unchanged (drop 0.5623 E0 / 0.5243 E1).
- **Phone-test metrics summary (mean ± SD over 3 seeds):** E0 phone Macro-F1 `0.0649 ± 0.0082`, accuracy `0.1167 ± 0.0058`; E1 phone Macro-F1 `0.4219 ± 0.0289`, accuracy `0.4933 ± 0.0176`.
- **Outputs:** `predictions/`, `results/final_phone_evaluation/` (metrics, H1–H4, sensitivities, verification report, figures), `notebooks/07_Final_Domain_Shift_Analysis.ipynb`, `reports/final_phone_evaluation_report.md`.
- **No frozen definitions, data, checkpoints, temperatures, thresholds or preprocessing were modified; E2 was not evaluated on phone data.**

