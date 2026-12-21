# Can You Trust Your Model Outside the Lab?

DSSC5113 Final Project — Option A (individual work).

**Research question:** "How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?"

**Scope (confirmatory):** two supervised models — **E0 ScratchCNN** (random initialisation) and **E1 fine-tuned ResNet-18** (ImageNet pretrained) — each trained with random seeds 0, 1, 2; primary metric: macro-F1. The four confirmatory hypotheses (H1 domain shift, H2 model comparison, H3 calibration, H4 selective prediction), their metrics, resampling procedures and decision rules are pre-registered in [`docs/hypothesis_preregistration.md`](docs/hypothesis_preregistration.md) (v1.1).

**Exploratory CLIP (E2):** completed zero-shot CLIP ViT-B/32 evaluation on the **web validation split only**, under the dated preregistration amendment [`docs/preregistration_amendment_clip_2026-12-21.md`](docs/preregistration_amendment_clip_2026-12-21.md) and protocol [`docs/clip_exploratory_protocol.md`](docs/clip_exploratory_protocol.md) (v1.1). E2 is exploratory and separate from the confirmatory hypotheses H1–H4; it does not replace E0/E1 and has not been evaluated on the phone test set. See [E2 — CLIP ViT-B/32 Zero-Shot Classification](#e2--clip-vit-b32-zero-shot-classification).

**Status (current — final project):**

- Web dataset: **1,146 accepted images** (Open Images V7 585 + Wikimedia Commons 561; all 10 classes ≥ 100); frozen group-aware split **917 train / 229 validation**.
- **Six training runs completed** (E0/E1 × seeds 0, 1, 2; 5 epochs each) on Google Colab GPU; training artifacts and validation predictions are stored under `experiments/`.
- **Validation analysis** completed (Stages 6 and 10; web validation only): see [`reports/validation_results_summary.md`](reports/validation_results_summary.md) and [`notebooks/06_Validation_Results_and_Analysis.ipynb`](notebooks/06_Validation_Results_and_Analysis.ipynb).
- **Calibration and selective prediction** completed on web validation only (Stage 7): seven frozen artifacts in `experiments/calibration/`; internal audit report 57/57 checks passed, `phone_test_used = false`.
- **E2 exploratory CLIP evaluation** completed on the web validation split (229 images): zero-shot CLIP ViT-B/32, Accuracy 0.947598, Macro-F1 0.945563, exploratory NLL 0.203895; five artifacts in `experiments/clip/`. **Not evaluated on the phone test set**; no phone-domain conclusions.
- **Final phone-test evaluation completed once** (Stage 13B, 2026-12-21) on the frozen 200-photo phone test set, through the guarded evaluation pipeline and after all model/temperature/threshold decisions were frozen. All 6 E0/E1 best checkpoints were evaluated (200 predictions each) with last-epoch and specimen-cluster sensitivity analyses; no model, temperature or threshold was tuned on phone data. Results: [`reports/final_phone_evaluation_report.md`](reports/final_phone_evaluation_report.md); analysis notebook: [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](notebooks/07_Final_Domain_Shift_Analysis.ipynb); summary: [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation). Independent verification: 55/55 checks PASS.
- **Raw training images and model checkpoints are not stored in GitHub history** (see [Reproducibility and data availability](#reproducibility-and-data-availability)). The six approved best checkpoints are published in the GitHub Release [`final-model-weights`](https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights); a verified local backup archive also exists outside the repository (same physical disk).

**Key results at a glance (seed-averaged mean ± SD across 3 seeds; phone n = 200, validation n = 229):**

| Model | Web validation Macro-F1 | Phone Macro-F1 | Domain drop [95% CI] (H1) |
|---|---:|---:|---|
| E0 ScratchCNN | 0.6271 ± 0.0242 | 0.0649 ± 0.0082 | **0.5623** [0.4943, 0.6199] — supported |
| E1 ResNet-18 | 0.9419 ± 0.0025 | 0.4219 ± 0.0289 | **0.5200** [0.4653, 0.5827] — supported |

**H2 (E1 − E0 phone Macro-F1): +0.3570 [0.2943, 0.4116] — supported.** Both models experience severe domain degradation; H2 compares phone-test performance, not the difference between domain drops (observed drop difference 0.0423, not separately tested). **H3b:** frozen validation-fitted temperature scaling did not transfer — NLL, ECE15 and Brier worsened on every run. **H4:** selective gain for E1 is +0.2399 [0.1669, 0.3142] (supported) at only 35.3% mean phone coverage (vs the 80% validation target); E0 is inconclusive. Full interpretation and caveats: [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).

**Key documents (entry points for an external reviewer):**

- [`docs/final_experiment_protocol.md`](docs/final_experiment_protocol.md) — frozen final evaluation protocol (`final_experiment_freeze_v1.0_2026-12-21`) and execution record.
- [`docs/hypothesis_preregistration.md`](docs/hypothesis_preregistration.md) — H1–H4, metrics, bootstrap procedures and decision rules (v1.1).
- [`docs/dataset_provenance_errata.md`](docs/dataset_provenance_errata.md) — web-dataset provenance findings and metadata gaps.
- [`docs/model_artifacts.md`](docs/model_artifacts.md) — checkpoint inventory, loading verification, security rationale, local backup and published weights release (`final-model-weights`).
- [`docs/evaluation_pipeline.md`](docs/evaluation_pipeline.md) — guarded evaluation pipeline, safety guards, validation dry-run and phone-execution record.
- [`reports/validation_results_summary.md`](reports/validation_results_summary.md) — historical Stage 10 validation-only analysis.
- [`reports/final_phone_evaluation_report.md`](reports/final_phone_evaluation_report.md) — final phone-test evaluation report (H1–H4, calibration, selective prediction, sensitivities, failure analysis, limitations).
- [`reports/final_project_report.pdf`](reports/final_project_report.pdf) — final project report PDF (2 pages; research question, data, architectures, loss, system design, experiments, results with confidence intervals, error analysis, negative result, limitations, ending with the required AI Use Statement).
- [`reports/failure_gallery.pdf`](reports/failure_gallery.pdf) — failure gallery: 15 distinct misclassified E1 ResNet-18 phone-test examples grouped by Lighting, Angle, Background, Look-alike class and Label-error review, with observed characteristics, hypotheses, label-error review and verification notes.
- [`notebooks/06_Validation_Results_and_Analysis.ipynb`](notebooks/06_Validation_Results_and_Analysis.ipynb) and [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](notebooks/07_Final_Domain_Shift_Analysis.ipynb) — executed analysis notebooks reading saved artifacts only.
- [`notebooks/08_Inference_Demo.ipynb`](notebooks/08_Inference_Demo.ipynb) and [`src/inference_demo.py`](src/inference_demo.py) — executed inference demo (one new input image, verified E1 checkpoint, frozen preprocessing, top predictions, frozen selective threshold).
- [`presentation/final_project_presentation.pptx`](presentation/final_project_presentation.pptx) and [`presentation/final_project_presentation.pdf`](presentation/final_project_presentation.pdf) — 5-slide defense presentation (editable PPTX + PDF).
- **Trained weights:** GitHub Release [`final-model-weights`](https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights) — six approved E0/E1 best checkpoints with manifest, SHA-256 sums and download/load instructions.

---

## Repository layout

```text
deep-learning-domain-shift/
├── README.md
├── requirements.txt                 # local base environment pins (macOS/MPS, Python 3.12.9)
├── requirements-clip.txt            # local E2 CLIP add-on pins (-r requirements.txt)
├── requirements-dev.txt             # local notebook tooling (-r requirements.txt)
├── requirements-colab.txt           # observed Colab supplemental versions (no torch/torchvision)
├── .gitignore
├── docs/
│   ├── hypothesis_preregistration.md              # v1.1: H1–H4, metrics, bootstrap, decision rules
│   ├── final_experiment_protocol.md               # frozen final protocol + Stage 13B execution record
│   ├── evaluation_pipeline.md                     # guarded pipeline, guards, dry-run, execution record
│   ├── model_artifacts.md                         # checkpoints, hashes, loading verification, backup/Release
│   ├── dataset_provenance_errata.md               # web-dataset provenance errata
│   ├── clip_exploratory_protocol.md               # E2 exploratory protocol v1.1 (frozen prompts/preprocessing/NLL)
│   ├── preregistration_amendment_clip_2026-12-21.md  # dated amendment permitting exploratory E2
│   └── DEVELOPMENT_LOG.md                         # concise chronological project history
├── notebooks/
│   ├── 01_Phone_Test_Set_Validation.ipynb            # read-only validation of the frozen phone test set
│   ├── 02_Preprocessing_and_Splitting.ipynb           # group-aware split, integrity checks, transforms
│   ├── 03_Training_Runs.ipynb                         # Colab GPU: six training runs + verification
│   ├── 04_Calibration_and_Selective_Prediction.ipynb # Stage 7: calibration and selective prediction (validation only)
│   ├── 05_CLIP_Zero_Shot_Exploratory.ipynb           # E2 exploratory CLIP zero-shot (web validation only)
│   ├── 06_Validation_Results_and_Analysis.ipynb      # Stage 10: validation figures, error and calibration analysis
│   ├── 07_Final_Domain_Shift_Analysis.ipynb          # Stage 13B: final phone evaluation analysis (saved results only)
│   └── 08_Inference_Demo.ipynb                       # one-cell inference demo on a new input image (verified E1 weights)
├── src/
│   ├── config.py                    # environment detection, paths, class mapping, seeds, device
│   ├── data.py                      # manifest checks, transforms, split utilities, integrity checks
│   ├── models.py                    # ScratchCNN (E0), ResNet-18 (E1)
│   ├── train.py                     # approved configs, seeding, training loop, checkpointing, verification
│   ├── calibration.py               # temperature scaling, metrics, bootstrap, selective prediction, audit
│   ├── clip_model.py                # E2 CLIP zero-shot helpers (prompts, preprocessing check, metrics, artifacts)
│   ├── inference_demo.py            # one-command E1 inference demo (verified checkpoint, frozen preprocessing)
│   └── evaluation/                  # guarded final-evaluation pipeline (protocol, guards, loader, inference,
│                                    #   metrics, bootstrap, run_evaluation)
├── tests/
│   ├── test_training_pipeline.py    # 70 technical checks (synthetic/technical, no phone test)
│   ├── test_calibration.py          # 318 synthetic checks for Stage 7 helpers
│   └── test_evaluation_pipeline.py  # 127 synthetic checks for the guarded evaluation pipeline
├── experiments/
│   ├── experiment_log.csv           # six approved runs, config hashes, environment, best epoch/metrics
│   ├── runs/<run_id>/               # scratchcnn_seed{0,1,2}, resnet18_seed{0,1,2}
│   │   ├── config.json              # approved config + config hash + environment
│   │   ├── history.csv              # per-epoch train/val metrics and LR
│   │   ├── run_status.json          # completion status, best epoch/metrics, timings
│   │   ├── val_predictions.csv      # 229 validation rows: logits, probs, y_true, y_pred, confidence
│   │   └── best_model.pt, last_checkpoint.pt   # local only, gitignored (not in GitHub)
│   ├── calibration/                 # seven frozen Stage 7 artifacts (see below)
│   ├── clip/                        # E2 exploratory artifacts: config.json, val_predictions.csv, metrics.json,
│   │                                #   confusion_matrix.png, run_metadata.json
│   └── runs_archive/                # obsolete 30-epoch pre-amendment run; local only, gitignored
├── data/
│   ├── test_phone/                  # frozen test set: 200 sanitized JPEGs + manifest.csv + SHA256SUMS
│   ├── manifests/                   # source audits, final manifest, train.csv, val.csv, split_info.json
│   └── raw/                         # training images; gitignored (not in GitHub)
├── predictions/                     # 8 saved phone-test prediction CSVs: 6 primary runs + 2 last-epoch runs
├── results/
│   ├── dry_run_validation/          # validation-only dry-run of the guarded pipeline (no phone data)
│   └── final_phone_evaluation/      # phone metrics, H1–H4 results, verification report, metadata, 10 figures
├── reports/
│   ├── validation_results_summary.md      # historical Stage 10 validation-only analysis
│   ├── final_phone_evaluation_report.md   # final phone-test evaluation report (Stage 13B)
│   ├── final_project_report.pdf           # final 2-page project report PDF (with AI Use Statement)
│   ├── failure_gallery.pdf                # failure gallery: 15 misclassified E1 phone-test examples
│   └── figures/                           # validation-stage figures (Stage 10)
├── presentation/
│   ├── final_project_presentation.pptx    # 5-slide defense presentation (editable)
│   └── final_project_presentation.pdf     # 5-slide defense presentation (PDF export)
├── demo/
│   └── synthetic_demo_input.png           # synthetic smoke-test input for the inference demo (not dataset/phone)
└── weights/                         # empty; best checkpoints are published via GitHub Release final-model-weights (not Git)
```

---

## Fixed class mapping

| class_id | class_name |
|---:|---|
| 0 | apple |
| 1 | banana |
| 2 | bell_pepper |
| 3 | carrot |
| 4 | cucumber |
| 5 | lemon |
| 6 | onion |
| 7 | orange |
| 8 | potato |
| 9 | tomato |

The same mapping is used in every manifest, model output, prediction file, confusion matrix, report and slide. Class IDs are never reordered.

---

## Dataset

### Web dataset (training pool)

- **1,146 images**: Open Images V7 585 (8 boxable classes, bounding-box crops) + Wikimedia Commons 561 (all 10 classes). No other sources (e.g. Fruits-360) were used. **Open Images source variants:** 532/585 Open Images files were downloaded from the Flickr `_k` (large, long side ≤ 2048 px) variant and 53/585 from the `_o` (original-size) variant; the Open Images source files are therefore not uniformly full-resolution originals (481/532 `_k` downloads are smaller than the Open Images `original_size_bytes`; median 0.44 MB vs 1.54 MB).
- **Final accepted counts:** apple 102, banana 102, bell_pepper 106, carrot 152, cucumber 112, lemon 100, onion 135, orange 109, potato 121, tomato 107.
- **Documented source–class confounding:** apple, banana and tomato come only from Open Images; lemon and onion only from Commons; bell_pepper, carrot, cucumber, orange and potato have mixed sources (see `data/manifests/split_info.json`).
- Per-image source, author, licence, attribution, source URL, original URL (where recorded), crop coordinates and hashes are recorded in `data/manifests/step2_final_manifest.csv` and preserved in `train.csv` / `val.csv`, with documented metadata gaps: 188 Step 1c records (53 Open Images + 135 Commons) have empty `original_url_used`, `original_width`, `original_height` and `phash_view`; the 135 Commons Step 1c records have no direct original download URL in `step2b_download_log_wikimedia_commons.csv` (the Commons source page URL, SHA-256 and dimensions are recorded); 6 Commons records have an empty `author` field (their `attribution` string begins with the literal `nan`); 46 Commons records have an empty `license_url`.
- Stage 9.7 provenance findings (URL variants, missing metadata, licence caveats, 35 loose-only Open Images records, reproducibility limitations) are documented in [`docs/dataset_provenance_errata.md`](docs/dataset_provenance_errata.md).

### Train/validation split (Stage 3)

- **Method:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the 1,146-image pool; target `class_name`; groups `group_id` so near-duplicate/series groups stay in one split. Fold 0 was selected by a pre-declared eligibility/balance rule (all 10 classes, class balance, chi-square check, ≥15 images per class, smallest max per-class source-share deviation).
- **Split:** 917 train / 229 validation (80.02% / 19.98%).
- **Class distribution (train / validation):** apple 83/19, banana 77/25, bell_pepper 87/19, carrot 125/27, cucumber 92/20, lemon 80/20, onion 113/22, orange 85/24, potato 89/32, tomato 86/21.
- **Source distribution (Open Images / Commons):** train 467/450, validation 118/111.
- **Integrity (29/29 checks):** unique IDs; zero train/validation overlap; zero `group_id` overlap; all group members in one split; all view paths exist and decode; zero exact SHA-256 duplicates across splits; zero cross-split pHash pairs ≤ 8; no test `image_id`/path/SHA-256/pHash ≤ 8 overlap with the frozen phone test set; `data/test_phone/SHA256SUMS` verifies 201/201 and the test set is unchanged.
- **Outputs (tracked):** `data/manifests/train.csv` (917 rows), `data/manifests/val.csv` (229 rows), `data/manifests/split_info.json`.

### Preprocessing (frozen, both models)

- **Evaluation / validation / test transform (deterministic):** aspect-preserving **letterbox** — resize longer side to 224 px (LANCZOS), centre-pad to 224×224 with fill value 0 (no crop, no distortion) → `ToTensor()` → ImageNet normalisation, mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
- **Training augmentation (train only, conservative, not tuned):** `RandomHorizontalFlip(p=0.5)`, `RandomRotation(±15°, bilinear, fill 0)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)`.
- Definitions live in `src/data.py`.

### Phone test set (`data/test_phone/`)

- **200 photographs**, 10 classes × 20 photos; each class has 5 physical specimens (`<class>_s1` … `<class>_s5`), each photographed under 4 lighting conditions (daylight, dim, flash, lamp). Backgrounds (black, wood, white, tabletop) and camera angles (45deg, side, close, top) are coupled to lighting by design: `black` ↔ `45deg`, `white` ↔ `close`, `wood` ↔ `side`, `tabletop` ↔ `top`; background and angle effects therefore cannot be separated in error analysis.
- **Capture:** iPhone 15 Pro Max; committed evaluation copies are sanitized 1200×1600 JPEG (quality 92, RGB) with all EXIF/GPS removed; original HEIC files are kept privately outside the repository. Original-file hashes are recorded in the manifest for traceability.
- **Manifest:** `data/test_phone/manifest.csv` (columns include `image_id, filename, class_name, class_id, specimen_id, lighting, background, camera_angle, collection_date, original_file_hash, original_filename, capture_datetime, sanitized_sha256, width, height`). `data/test_phone/SHA256SUMS` lists SHA-256 for every committed image and the manifest.
- **Freeze / lock:** commit `8a4e26329ac746583fa85641ecec1643b6148b10`, git tag `test-set-lock`, locked on 2026-12-20; manifest SHA-256 `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`. Do not add, remove, relabel or edit any file in `data/test_phone/` after this commit; verify with `shasum -a 256 -c SHA256SUMS` (macOS) or `sha256sum -c SHA256SUMS` inside `data/test_phone/`.
- **Evaluation rule:** the phone test set is evaluated **once**, only after all model, temperature and threshold choices are frozen on validation data. **The single guarded evaluation was performed on 2026-12-21 (Stage 13B)** through `src/evaluation/run_evaluation.py` after explicit authorization; the test set was not modified. A second run is refused by the pipeline's non-empty-output guard. Results: [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).

---

## Models

### E0 — ScratchCNN

Randomly initialised 4-block CNN: Conv3×3 → BatchNorm → ReLU → MaxPool(2) repeated with channels **32 → 64 → 128 → 256**, Global Average Pooling, Dropout 0.3, Linear(256 → 10). **391,466 trainable parameters.** Implemented in `src/models.py::ScratchCNN`.

### E1 — ResNet-18

torchvision ResNet-18 with ImageNet-1K V1 pretrained weights (`ResNet18_Weights.IMAGENET1K_V1`); final fully connected layer replaced by Linear(512 → 10); **full fine-tuning** (all layers trainable). **11,181,642 trainable parameters.** Implemented in `src/models.py::build_resnet18`.

---

## Training configuration (frozen, preregistration amendment v1.1)

Both models share one approved configuration in `src/train.py::TRAINING_CONFIGS`:

| Parameter | ScratchCNN (E0) | ResNet-18 (E1) |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | 1e-3 | 1e-4 |
| Betas / eps | (0.9, 0.999) / 1e-8 | (0.9, 0.999) / 1e-8 |
| Weight decay | 1e-4 | 1e-4 |
| Batch size | 32 | 32 |
| Loss | CrossEntropyLoss | CrossEntropyLoss |
| Epochs | 5 | 5 |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR |
| T_max / eta_min | 5 / 1e-6 | 5 / 1e-6 |
| Precision / AMP | FP32 / off | FP32 / off |
| Early stopping | none | none |
| Seeds | 0, 1, 2 | 0, 1, 2 |
| Config hash | `359bd07ba00255f51d685b41ea0c2c8533c9eb2338d790fd136f14d7ad99b177` | `06750ebadb6c5b6de1291e1faf6a9bfb05364d9091b6c973c729164e9ec2e4c8` |

- **Budget amendment:** the original budget (30 epochs ScratchCNN / 12 epochs ResNet-18) was reduced to **5 epochs with `T_max = 5`** for both models before any model result was reported (preregistration v1.1 amendment log, 2026-12-20); all other hyperparameters, hypotheses, metrics and decision rules are unchanged. A preliminary old-budget ScratchCNN seed 0 run (1 completed epoch) is archived separately and excluded from all results.
- **Checkpoint selection rule (frozen):** for each run, highest validation Macro-F1; tie → lower validation NLL; tie → earlier epoch.
- **Dataset version:** `train-693c32d1_val-4582ace7` (SHA-256 prefixes of the frozen manifests), recorded in every run's `config.json`.

---

## Validation results (web validation only — NOT phone test)

All numbers below are computed on the **229 web validation images** from the saved `val_predictions.csv` files. They are not phone-test results. This section preserves the Stage 6/7/10 validation-stage analysis; the single final phone-test evaluation was performed later (Stage 13B) and is reported separately in [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).

### Training and Stage 6 validation analysis

Per-seed Macro-F1 (best checkpoint): ScratchCNN 0.633821 / 0.600319 / 0.647295 (best epochs 5/5/5); ResNet-18 0.944243 / 0.942194 / 0.939190 (best epochs 5/4/4).

| Model | Macro-F1 | Accuracy | NLL | Brier | ECE15 |
|---|---:|---:|---:|---:|---:|
| ScratchCNN (E0) | 0.6271 ± 0.0242 | 0.6332 ± 0.0200 | 1.1349 ± 0.0254 | 0.5286 ± 0.0122 | 0.1502 ± 0.0102 |
| ResNet-18 (E1) | 0.9419 ± 0.0025 | 0.9403 ± 0.0025 | 0.2099 ± 0.0069 | 0.0962 ± 0.0019 | 0.0574 ± 0.0043 |

(mean ± sample SD across seeds 0–2.)

Observations (validation only): ResNet-18 exceeds ScratchCNN by ≈ 31.5 pp in mean Macro-F1 and is more stable across seeds. On validation, ResNet-18 train Macro-F1 is ≈ 0.997–0.998 versus ≈ 0.94 validation (possible overfitting; only 5 epochs). ScratchCNN may not have converged within 5 epochs, but this is not established. High-confidence validation errors (confidence ≥ 0.90) occur only for ResNet-18 and are all onion → potato. Validation per-class counts are small (19–32).

### Stage 7 — calibration and selective prediction (validation only)

**Temperature scaling (H3a).** For each (model, seed), one scalar `T*` is fitted by minimising validation NLL of `softmax(z / T)` on the saved validation logits: bounded optimisation on `log T ∈ [log 0.05, log 50]`, start `T = 1`, tolerance 1e-8, verified against a dense grid of 10,000 log-spaced temperatures in `[0.01, 100]`. Temperature scaling never changes `argmax`, accuracy or Macro-F1 (verified: change exactly 0). Scope is the **229 validation images**; the H3a paired bootstrap (`B = 10,000`, seed 2026, same resample indices before/after, `T*` held fixed, percentile linear) is a **conditional fit-consistency analysis**, not a generalisation interval and not a phone-test result.

| Run | T* | NLL before → after | ECE15 before → after | Brier before → after | H3a classification | ECE classification |
|---|---:|---|---|---|---|---|
| `scratchcnn_seed0` | 0.672923 | 1.110046 → 1.044086 | 0.148267 → 0.039190 | 0.515560 → 0.481502 | conditional fit-consistency check passed | improved |
| `scratchcnn_seed1` | 0.670006 | 1.160898 → 1.094692 | 0.141048 → 0.062568 | 0.539624 → 0.505990 | conditional fit-consistency check passed | no detectable change |
| `scratchcnn_seed2` | 0.713751 | 1.133642 → 1.086966 | 0.161215 → 0.076916 | 0.530559 → 0.501987 | conditional fit-consistency check passed | improved |
| `resnet18_seed0` | 0.653270 | 0.205859 → 0.174195 | 0.053093 → 0.041168 | 0.095641 → 0.088621 | conditional fit-consistency check passed | no detectable change |
| `resnet18_seed1` | 0.603260 | 0.205921 → 0.165624 | 0.061602 → 0.040250 | 0.094651 → 0.090063 | conditional fit-consistency check passed | improved |
| `resnet18_seed2` | 0.738270 | 0.217898 → 0.197835 | 0.057603 → 0.023068 | 0.098384 → 0.094130 | conditional fit-consistency check passed | improved |

**Selective prediction (H4 preparation).** Primary confidence is the uncalibrated max-softmax probability; per (model, seed) the threshold is `τ = numpy.percentile(validation confidence, 20, method="linear")` (20th percentile, target 80% validation coverage); predictions with `confidence ≥ τ` are accepted (ties accepted). On validation this accepts 183/229 images (coverage 0.799127; 0 ties at τ). The temperature-scaled threshold is a secondary sensitivity analysis only.

| Run | τ (primary) | Selective accuracy (val) | Selective risk (val) | Selective gain (val) | Selective Macro-F1 (val) |
|---|---:|---:|---:|---:|---:|
| `scratchcnn_seed0` | 0.332474 | 0.699454 | 0.300546 | +0.061899 | 0.692302 |
| `scratchcnn_seed1` | 0.334034 | 0.693989 | 0.306011 | +0.082635 | 0.674450 |
| `scratchcnn_seed2` | 0.335156 | 0.699454 | 0.300546 | +0.048799 | 0.690243 |
| `resnet18_seed0` | 0.831946 | 0.989071 | 0.010929 | +0.045840 | 0.989402 |
| `resnet18_seed1` | 0.782032 | 1.000000 | 0.000000 | +0.061135 | 1.000000 |
| `resnet18_seed2` | 0.819335 | 0.983607 | 0.016393 | +0.044742 | 0.985027 |

These validation operating points are descriptive and were frozen as inputs for the single final phone-test evaluation. **H4 is not confirmed on web validation**; the confirmatory H4 test (paired bootstrap over phone-test photos with frozen τ, boundary convention and degeneracy rule) belongs to the phone-test evaluation, which was subsequently performed once (Stage 13B). H3b (transfer of frozen `T*` to phone-test NLL/ECE/Brier) was likewise evaluated there and is a negative result. See [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).

### Frozen Stage 7 artifacts (`experiments/calibration/`)

Seven files, verified by the internal audit (57/57 checks passed, `phone_test_used = false`):

- `decisions.json` — canonical frozen decisions (`T*`, `τ`, validation coverage/selective metrics per run, config hashes, manifest hash, protocol version). The canonical path is `experiments/calibration/decisions.json`; `results/` is not used for decisions. (Preregistration v1.1 text refers to `results/decisions.json`; the path relocation is a documented implementation decision with no methodological change.)
- `temperatures.json` — T* per run, optimiser metadata, bounds, grid verification, log-probability cross-check.
- `thresholds.json` — τ per run, percentile rule, accepted counts, accepted-per-class, secondary temperature-scaled threshold.
- `calibration_metrics.csv` — NLL, ECE15/10/20, Brier, confidence statistics, accuracy/Macro-F1 before/after, H3a conditional bootstrap CIs and classifications.
- `selective_metrics.csv` — 12 rows (primary uncalibrated + secondary temperature-scaled): coverage, selective accuracy/risk/gain, selective Macro-F1, AURC (preregistered tie-break and tie-aware step-curve sensitivity).
- `reliability_data.csv` — non-empty 15-bin reliability rows for baseline and calibrated predictions.
- `audit_report.json` — 57-check Stage 7 audit, file SHA-256 hashes, environment, input list (repository-relative paths), `phone_test_used = false`.

**Do not refit `T*` or `τ` and do not overwrite these artifacts.** The final guarded phone-test evaluation must read them unchanged from this canonical path.

---

## Final phone-test evaluation results (Stage 13B, single guarded evaluation)

On **2026-12-21** the frozen phone test set (200 photographs: 10 classes × 20; 50 physical specimens × 4 lighting conditions) was evaluated **once** through the guarded pipeline (`src/evaluation/run_evaluation.py`, protocol `final_experiment_freeze_v1.0_2026-12-21`), after explicit authorization and after all model, temperature and threshold decisions had been frozen. All six E0/E1 best checkpoints produced 200 predictions each; no model was retrained, no temperature or threshold was refitted, no preprocessing was changed and **E2 CLIP was not evaluated on phone data**. All numbers below are computed from the saved predictions in `predictions/` and saved outputs in `results/final_phone_evaluation/`; independent verification passed **55/55** checks (`results/final_phone_evaluation/verification_report.json`). Full scientific report: [`reports/final_phone_evaluation_report.md`](reports/final_phone_evaluation_report.md); analysis notebook: [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](notebooks/07_Final_Domain_Shift_Analysis.ipynb).

### Primary results (seed-averaged; mean ± sample SD across seeds 0–2)

| Model | Web validation Macro-F1 | Phone Macro-F1 | Phone accuracy | H1 domain drop [95% CI] | H1 decision |
|---|---:|---:|---:|---|---|
| E0 ScratchCNN | 0.6271 ± 0.0242 | **0.0649 ± 0.0082** | 0.1167 ± 0.0058 | **0.5623** [0.4943, 0.6199] | **supported** |
| E1 ResNet-18 | 0.9419 ± 0.0025 | **0.4219 ± 0.0289** | 0.4933 ± 0.0176 | **0.5200** [0.4653, 0.5827] | **supported** |

Per-seed phone Macro-F1: E0 0.0618 / 0.0742 / 0.0586; E1 0.4502 / 0.3924 / 0.4231 (seeds 0 / 1 / 2). **H1 as a whole is fully supported:** both models experience severe domain degradation when moving from web validation images to real phone photos.

### Confirmatory hypotheses H2, H3b and H4

| Hypothesis | Estimate | 95% CI | Decision |
|---|---:|---|---|
| **H2** E1 − E0 phone Macro-F1 | **+0.3570** | [0.2943, 0.4116] | **supported** (all 3 seeds positive; accuracy difference +0.3767 [0.3017, 0.4500]) |
| **H3b** phone calibration after frozen `T*` | NLL, ECE15 and Brier **worsened for all 6 runs** | per-seed paired bootstrap | descriptive negative result |
| **H4** E1 selective gain at frozen τ | **+0.2399** | [0.1669, 0.3142] | **supported** at **0.353 mean coverage** (29.5–42.0% accepted) |
| **H4** E0 selective gain at frozen τ | +0.0279 | [−0.0075, 0.0653] | **inconclusive** (coverage 0.473) |

- **H2 interpretation limit:** ResNet-18 substantially outperforms ScratchCNN on the phone test set. Both models nevertheless experience severe domain degradation. Although the observed domain drop is numerically smaller for ResNet-18 (0.520 vs 0.562; difference 0.0423), the experiment did **not** separately test the statistical significance of the difference between domain drops. H2 compares phone-test performance, not drop magnitudes.
- **H3a vs H3b:** H3a (conditional validation fit-consistency check, Stage 7) passed for all 6 runs and is distinct from H3b. For H3b, validation-fitted temperature scaling **did not transfer** to the phone domain: applying the frozen temperatures (all `T* < 1`) sharpened the predictive distributions and worsened NLL, ECE15 and Brier across all six runs (E0 mean ΔNLL +0.4787 ± 0.0387, ΔECE15 +0.0985 ± 0.0073, ΔBrier +0.0798 ± 0.0046; E1 mean ΔNLL +0.3139 ± 0.1389, ΔECE15 +0.1090 ± 0.0207, ΔBrier +0.0819 ± 0.0282). This is a genuine, pre-registered negative result; it does not by itself prove that every baseline model was over-confident in every relevant sense, and no temperature was refitted on phone data.
- **H4 coverage caveat:** selective prediction improves accuracy among accepted ResNet-18 predictions, but the frozen validation threshold transfers poorly in terms of coverage: only approximately **35.3%** of phone images are accepted on average (29.5–42.0%), compared with the **80% target** on validation. This is **not** a successful preservation of the original 80% operating point. Respecting the pre-registration, the H4 statistical decision (E1 supported) is unchanged. Secondary temperature-scaled confidence: E1 supported (+0.2146 [0.1466, 0.2842], coverage 0.375); E0 inconclusive (+0.0210 [−0.0074, 0.0506], coverage 0.572).

### Sensitivity analyses (secondary, pre-approved)

- **Specimen-cluster bootstrap** (50 specimens × 4 photos; primary remains the photo-level bootstrap): CIs widen but **no decision changes** — H1 E0 [0.4958, 0.6211] supported, E1 [0.4581, 0.6120] supported; H2 [0.2708, 0.4168] supported; H4 E0 inconclusive, E1 [0.1500, 0.3189] supported.
- **Last-epoch checkpoints** (epoch 5 instead of best-validation checkpoints): E0 H1 unchanged (0.5623, identical weights); E1 H1 0.5243 [0.4688, 0.5866], supported. Last-epoch phone Macro-F1 differs only for `resnet18_seed1` (0.3790 vs best 0.3924) and `resnet18_seed2` (0.4012 vs best 0.4231); conclusions unchanged.

### Failure analysis (exploratory, descriptive; saved predictions and manifest metadata only)

- **E0 ScratchCNN** collapses close to chance (accuracy 0.117; Macro-F1 0.065) and predicts mostly `onion` (386/600 evaluations); it never predicts apple, bell_pepper, orange or tomato.
- **E1 ResNet-18** retains partial skill (accuracy 0.493; Macro-F1 0.422) but never predicts apple and strongly over-predicts cucumber/lemon; top confusion pairs are carrot→cucumber (39/60), apple→lemon (36/60), banana→cucumber (32/60), orange→lemon (25/60), tomato→onion (25/60).
- **Conditions:** E1 accuracy is lowest under lamp (0.400), wood background (0.393) and side angle (0.393). Lighting, background and angle are coupled by design; these are observations, not causal attributions. Visual inspection of selected misclassifications for the separate failure gallery is documented in [`reports/failure_gallery.pdf`](reports/failure_gallery.pdf); conditions are coupled by design and causes are not established.
- **Limitations:** 200 photos from one phone and one environment; four correlated photos per specimen; coupled shift factors; validation selection optimism; approximate percentile bootstrap; failure analysis is descriptive and not causal. See [`reports/final_phone_evaluation_report.md`](reports/final_phone_evaluation_report.md) §14.

**Reproducibility artifacts:** [`predictions/`](predictions/) (8 CSVs: 6 primary + 2 last-epoch), [`results/final_phone_evaluation/`](results/final_phone_evaluation/) (`final_evaluation_results.json`, `phone_metrics.json`, `run_metadata.json`, `verification_report.json` 55/55 PASS, `dataset_summary.json`, `web_validation_reference.json`, `last_epoch_sensitivity/`, 10 figures), [`notebooks/07_Final_Domain_Shift_Analysis.ipynb`](notebooks/07_Final_Domain_Shift_Analysis.ipynb).

---

## E2 — CLIP ViT-B/32 Zero-Shot Classification

E2 is an **exploratory** experiment defined by [`docs/clip_exploratory_protocol.md`](docs/clip_exploratory_protocol.md) (v1.1) and permitted by the dated amendment [`docs/preregistration_amendment_clip_2026-12-21.md`](docs/preregistration_amendment_clip_2026-12-21.md). All E2 numbers below are **web-validation-only** results from `experiments/clip/`.

### 5.1 Experiment objective

E2 explores whether a pretrained vision-language model (CLIP) can classify the ten fruit/vegetable categories **without task-specific supervised training**. It is a zero-shot classification experiment, not fine-tuning: CLIP was not trained on this dataset.

- E2 is an **exploratory** experiment, separate from and not part of the original confirmatory hypotheses H1–H4.
- E2 does **not** replace E0 or E1 and does not modify their training, checkpoints, predictions, calibration or reported results.
- E2 was evaluated **only on the web validation dataset** (229 images).
- **No phone-domain conclusions** can be drawn from E2: it has not been evaluated on the phone test set.

### 5.2 Model

- **Model:** `openai/clip-vit-base-patch32` — CLIP ViT-B/32 with pretrained **OpenAI CLIP** weights.
- **Implementation:** Hugging Face Transformers (`CLIPModel` / `CLIPProcessor`, `transformers==5.27.0`).
- **Resolved model revision:** `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (recorded from the Hugging Face Hub; weights were served from the local cache at this pinned revision).
- **Weight file:** `pytorch_model.bin` (605,247,071 bytes), SHA-256 `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`.
- Zero-shot inference only: no fine-tuning, linear probing, adapters or prompt learning; the model is frozen in `eval()` mode.

### 5.3 Zero-shot prompts

Exactly **10 frozen prompts — one per class**, in canonical `class_id` order 0–9:

| class_id | class_name | exact prompt |
|---:|---|---|
| 0 | apple | `a photo of an apple` |
| 1 | banana | `a photo of a banana` |
| 2 | bell_pepper | `a photo of a bell pepper` |
| 3 | carrot | `a photo of a carrot` |
| 4 | cucumber | `a photo of a cucumber` |
| 5 | lemon | `a photo of a lemon` |
| 6 | onion | `a photo of an onion` |
| 7 | orange | `a photo of an orange` |
| 8 | potato | `a photo of a potato` |
| 9 | tomato | `a photo of a tomato` |

- **No prompt ensembling** was used; **no prompt tuning** was performed; no synonym or plural prompt variants were introduced.
- The prompt set was fixed in advance by the exploratory protocol v1.1, before any CLIP inference. Prompt-list SHA-256: `edff5ead5a1499f6d73e273ade5291e2419624cc073fa315a5133c98a89b7778` (SHA-256 of the 10 prompts joined by `\n` in class order).

### 5.4 Preprocessing

Official CLIP preprocessing from `CLIPProcessor` / `CLIPImageProcessor` (not the E0/E1 transform):

- RGB conversion.
- Resize the **shortest edge to 224 px** with **bicubic** interpolation (`resample=3`).
- **Center crop to 224 × 224**.
- Rescale by **1/255**.
- CLIP normalisation: mean `(0.48145466, 0.4578275, 0.40821073)`, standard deviation `(0.26862954, 0.26130258, 0.27577711)`.

**ImageNet normalisation and letterboxing were not used for CLIP** (the E0/E1 `src/data.py::build_eval_transform` pipeline is not applied to E2).

### 5.5 Similarity and logits

CLIP produces one image embedding and ten text embeddings, each L2-normalised; their dot products give cosine similarity scores `S` (shape 229 × 10) in `[-1, 1]`. Logits were formed with the pretrained model's own learned logit scale:

```text
logits = cosine_similarity * exp(model.logit_scale)
```

- Raw `model.logit_scale`: **4.605170249938965** (≈ 4.60517); exponentiated scale `exp(model.logit_scale)`: **100.00000639508755** (≈ 100.000006); both finite and positive (recorded in `config.json`, `metrics.json`, `run_metadata.json`).
- The formula matches the installed `transformers.CLIPModel.forward` (`logits_per_image = (image_embeds @ text_embeds.T) * logit_scale.exp()`); verified on the first 32 validation images: max absolute difference **4.735e-06** (tolerance 1e-3).
- **The softmax outputs are not treated as calibrated probabilities.** No temperature scaling or additional calibration was applied to E2. The CLIP NLL (`p = softmax(logits)`, `NLL = −mean ln p[y_true]`) is an exploratory metric defined by the pretrained learned logit scale and should **not** be interpreted as directly comparable with the calibrated/supervised E0/E1 NLL.

### 5.6 Dataset

- Existing **web validation split** only: `data/manifests/val.csv`, **229 images**, **10 classes** (class support 19, 25, 19, 27, 20, 20, 22, 24, 32, 21 for class_id 0–9), manifest SHA-256 `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f`.
- Training images and the frozen phone test set were **not** used for E2. No phone-test images were opened, loaded or evaluated.

### 5.7 Results (web validation only, n = 229)

| Metric | E2 CLIP |
|---|---:|
| Accuracy | 0.947598 |
| Macro Precision | 0.947184 |
| Macro Recall | 0.946506 |
| Macro-F1 | 0.945563 |
| Exploratory NLL | 0.203895 |

Comparison with the existing E0/E1 web-validation results (E0/E1 are means of the stored per-seed best-checkpoint `run_status.json` values; not recomputed):

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| E0 ScratchCNN | 0.633188 | 0.627145 |
| E1 ResNet-18 | 0.940320 | 0.941876 |
| E2 CLIP ViT-B/32 | 0.947598 | 0.945563 |

Interpretation (web validation only):

- E2 achieved the **highest observed validation Accuracy and Macro-F1** among the three models.
- Its advantage over E1 is **small** (Accuracy +0.0073, Macro-F1 +0.0037) and the results do **not** establish statistical superiority (no hypothesis test or confidence interval is defined for E2).
- The comparison involves **different model paradigms** (from-scratch training, supervised fine-tuning, zero-shot vision-language classification) and **different preprocessing pipelines** (letterbox + ImageNet normalisation vs official CLIP preprocessing); NLL definitions also differ. The validation set is relatively small (229 images, 19–32 per class), and one fixed prompt set was used.
- E2 has **not** been evaluated on the phone domain. These findings must **not** be generalised beyond the evaluated validation dataset, and CLIP should not be claimed to be definitively better than ResNet-18.

Per-class metrics, timing details and the raw 10×10 confusion matrix are in `experiments/clip/metrics.json`; the confusion matrix figure is `experiments/clip/confusion_matrix.png`.

### 5.8 Reproducibility

- **Resolved model revision:** `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` (`openai/clip-vit-base-patch32`).
- **Weight SHA-256:** `pytorch_model.bin` → `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` (verified from the local snapshot at the pinned revision).
- **Frozen prompts:** 10 prompts listed in §5.3; prompt-list SHA-256 `edff5ead5a1499f6d73e273ade5291e2419624cc073fa315a5133c98a89b7778`.
- **Preprocessing:** official CLIP processor defaults (§5.4), verified programmatically against protocol v1.1.
- **Inference configuration:** batch size 32, float32, AMP off, `model.eval()`, `torch.no_grad()`, seed 2026, device `mps`; two identical passes. Reproducibility check: predicted labels identical between passes, `max |Δsimilarity| = 0.0` (tolerance 1e-5), no NaN/Inf, 10-class ordering preserved — **PASS**.
- **Validation dataset:** `data/manifests/val.csv` (229 images; SHA-256 above).
- **Timings (recorded, environment-dependent):** model + processor loading 2.075 s; inference pass 1 6.332 s (27.65 ms/image); pass 2 5.579 s.
- **Environment:** Python 3.12.9, torch 2.14.0, torchvision 0.29.0, transformers 5.27.0, huggingface_hub 2.6.0, safetensors 0.8.0, numpy 2.2.6, pandas 2.3.3, pillow 13.0.0, scikit-learn 1.7.2, matplotlib 3.10.7 (recorded in `experiments/clip/config.json`). Pretrained CLIP weights are obtained from the Hugging Face Hub at the pinned revision and are **not** stored in the repository.
- **Artifacts:** [`experiments/clip/config.json`](experiments/clip/config.json), [`experiments/clip/val_predictions.csv`](experiments/clip/val_predictions.csv) (229 rows; all 10 cosine similarities and all 10 logits plus IDs/names per image), [`experiments/clip/metrics.json`](experiments/clip/metrics.json), [`experiments/clip/confusion_matrix.png`](experiments/clip/confusion_matrix.png), [`experiments/clip/run_metadata.json`](experiments/clip/run_metadata.json).
- **Notebook:** [`notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb`](notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb) (11/11 code cells executed; 16/16 verification checks passed).
- **Source:** [`src/clip_model.py`](src/clip_model.py).
- **Reproduce:** open notebook 05 in local Jupyter/VS Code with the E2 dependencies above; it loads `openai/clip-vit-base-patch32` at the pinned revision (from local cache or the Hugging Face Hub), verifies revision/weight hashes/processor/prompts, runs zero-shot inference on the 229 validation images, and writes the five artifacts to `experiments/clip/`. It does not require E0/E1 checkpoints and does not access the phone test set.

### 5.9 Limitations and next steps

**Current status**

- E0 ScratchCNN: completed (web validation analysis, frozen calibration/selective artifacts and final phone-test evaluation).
- E1 ResNet-18: completed (web validation analysis, frozen calibration/selective artifacts and final phone-test evaluation).
- Calibration and selective prediction (Stage 7): fitted on **web validation only**; frozen artifacts in `experiments/calibration/` unchanged. Their transfer to the phone domain was evaluated once in Stage 13B (H3b negative result; H4 selective gain supported for E1 with a coverage caveat).
- E2 exploratory CLIP evaluation: completed on **web validation only**; artifacts in `experiments/clip/`. Not evaluated on the phone test set.
- Phone-domain evaluation: **completed** — one guarded final evaluation (Stage 13B, 2026-12-21) on the frozen 200-photo test set; results in [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).
- Final guarded phone-test evaluation: **performed once and verified (55/55 checks PASS)**; a second run is refused by the pipeline output guards.

**Limitations and future work**

- E2 is a single zero-shot experiment with one frozen prompt per class; prompt sensitivity, prompt ensembles and fine-tuning were not explored.
- Cosine similarities and softmax(logits) are not calibrated probabilities; E2 NLL is exploratory and not directly comparable to E0/E1 NLL; no calibration or selective-prediction analysis was applied to CLIP.
- Web-validation comparisons with E0/E1 are descriptive only: different paradigms, preprocessing and objectives, small validation set, no statistical superiority claim, and no generalisation beyond the validation data.
- The exploratory E2 evaluation does not change the confirmatory H1–H4 protocol; any future E2 phone-test evaluation would require a separate dated amendment. The confirmatory phone-test evaluation of E0/E1 was performed once in Stage 13B and is reported in [Final phone-test evaluation results](#final-phone-test-evaluation-results-stage-13b-single-guarded-evaluation).

---

## Notebooks (actual files)

- `notebooks/01_Phone_Test_Set_Validation.ipynb` — read-only validation of the frozen phone test set: manifest structure, 10 × 20 class balance, specimen/condition design, EXIF check, SHA-256 verification. Writes no files and never modifies `data/test_phone/`.
- `notebooks/02_Preprocessing_and_Splitting.ipynb` — group-aware train/validation split, 29 integrity checks, preprocessing and augmentation definitions (`src/data.py`); regenerates `data/manifests/train.csv`, `val.csv`, `split_info.json` (requires local `data/raw/`).
- `notebooks/03_Training_Runs.ipynb` — Google Colab GPU notebook for the six approved training runs (E0/E1 × seeds 0–2): environment setup, Drive mount, dataset/config validation, training, monitoring, and verification. Writes `config.json`, `history.csv`, `run_status.json`, `val_predictions.csv` and checkpoints under `MyDrive/deep-learning-domain-shift/experiments/`. It never accesses the phone test set.
- `notebooks/04_Calibration_and_Selective_Prediction.ipynb` — Stage 7 calibration and selective prediction (validation only): loads the six `experiments/runs/<run_id>/{val_predictions.csv, config.json, run_status.json}` files and `data/manifests/val.csv`, fits `T*`, computes calibration/selective metrics, and writes the seven artifacts to `experiments/calibration/`. It refuses to overwrite existing frozen decisions (`decisions.json`) and never accesses the phone test set. No checkpoints or inference are needed.
- `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb` — E2 exploratory zero-shot CLIP ViT-B/32 (validation only): verifies environment, canonical class mapping, frozen prompts, resolved model revision/weight hashes and official CLIP preprocessing; runs two identical inference passes on the 229 web validation images; saves predictions/similarities/logits, metrics, confusion matrix, config and metadata to `experiments/clip/`. Never accesses the phone test set.
- `notebooks/06_Validation_Results_and_Analysis.ipynb` — Stage 10 web-validation analysis (23 cells: 14 markdown + 9 code; executed top-to-bottom, 0 errors): reads frozen `val_predictions.csv` and Stage 7/CLIP artifacts, reproduces validation tables, confusion matrices, reliability diagrams, risk–coverage curves and validation error examples, and writes figures to `reports/figures/`. No training, inference or phone-test access.
- `notebooks/07_Final_Domain_Shift_Analysis.ipynb` — Stage 13B final analysis (23 cells: 13 markdown + 10 code; executed top-to-bottom, 0 errors, 10 figures): reads **only** saved `predictions/*.csv` and `results/final_phone_evaluation/*`; reproduces phone metrics, H1–H4, calibration/selective results, sensitivities and failure analysis. No model inference, no phone image access, no result regeneration.
- `notebooks/08_Inference_Demo.ipynb` — one-cell inference demo (9 cells: 5 markdown + 4 code; executed top-to-bottom, 0 errors): loads the verified frozen E1 ResNet-18 `resnet18_seed0` best checkpoint, applies the exact frozen evaluation preprocessing to one **new synthetic** smoke-test image (`demo/synthetic_demo_input.png`), displays the predicted class, confidence, top-5 probabilities and frozen selective-threshold decision. It refuses phone-test paths and performs no training/calibration/refit.

Recommended reading and execution order: **01 → 02 → 03 → 04 → 05 → 06 → 07 → 08** (notebook 04 uses the historical `jupyter-ds` kernel, notebook 03 runs on a Google Colab GPU, and notebook 08 requires the downloaded E1 checkpoint; notebooks 06–07 read saved results only, and notebook 08 runs inference on the single synthetic demo input).

The single phone-test evaluation itself was executed through the guarded CLI pipeline (`src/evaluation/run_evaluation.py`), not from a notebook; Notebook 07 analyses the saved outputs only.

---

## Presentation

- [`presentation/final_project_presentation.pptx`](presentation/final_project_presentation.pptx) — editable 5-slide defense deck (16:9; native editable shapes, charts and tables; speaker notes included).
- [`presentation/final_project_presentation.pdf`](presentation/final_project_presentation.pdf) — PDF export rendered from the deck.

Slides: **(1)** research question and experimental design; **(2)** models and methodology; **(3)** validation results; **(4)** real-world domain shift on the phone test; **(5)** reliability, limitations and conclusion. Every number is traceable to the saved results and [`reports/final_phone_evaluation_report.md`](reports/final_phone_evaluation_report.md).

---

## Failure Gallery

- [`reports/failure_gallery.pdf`](reports/failure_gallery.pdf) — **15 distinct misclassified examples** from the primary E1 ResNet-18 phone-test evaluation (seed 0 predictions; all 15 are also misclassified by seeds 1 and 2), 3 examples per group: **Lighting**, **Angle**, **Background**, **Look-alike class**, and **Label error review**. Each entry reports image_id, true/predicted class, uncalibrated confidence, specimen ID, lighting, background, camera angle, category, observed visual characteristics and a clearly separated plausible interpretation (hypothesis). Source images are shown read-only and unchanged. The PDF contains the complete gallery and verification note: **0 confirmed label errors**; three ambiguous misclassifications were reviewed and the ground truth was retained under the frozen annotation rules.

---

## Inference Demo

- **Notebook (one cell to run inference):** [`notebooks/08_Inference_Demo.ipynb`](notebooks/08_Inference_Demo.ipynb) — executed, 0 errors.
- **Standalone command:** [`src/inference_demo.py`](src/inference_demo.py) — verified E1 checkpoint loading, exact frozen `letterbox224_imagenet_v1` preprocessing, predicted class, confidence, top-5 probabilities and frozen selective-threshold decision.

**Prerequisite:** download the E1 weights from the GitHub Release [`final-model-weights`](https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights) and place `resnet18_seed0_best_model.pt` at `experiments/runs/resnet18_seed0/best_model.pt` (the loader verifies SHA-256 `bcee607893aa925dfa4efcba1e416368dd54d2b0ee936a7d582e3a907263a4d5`, size and metadata before loading). Checkpoints are not stored in Git history.

```bash
# from the repository root (after downloading the weights into experiments/runs/<run_id>/best_model.pt)
python3 -m src.inference_demo --image demo/synthetic_demo_input.png --run-id resnet18_seed0 --top-k 5
```

The default smoke-test input `demo/synthetic_demo_input.png` is a **programmatically generated synthetic illustration** (not a dataset image and not a phone-test image). Replace `--image` with a path to your own new JPEG/PNG image; the script **refuses** paths containing `test_phone` / inside `data/test_phone/`. Smoke-test result on the synthetic image: predicted `tomato` (class 9), uncalibrated confidence `0.4288`, frozen threshold `τ = 0.8319` → **not accepted** (the model abstains at the frozen validation operating point). Confidence is **not** a guarantee of correctness; see `docs/model_artifacts.md` for loading details and `reports/final_phone_evaluation_report.md` for the phone-domain limitations.

---

## Trained Weights (GitHub Release)

**Release URL:** [`https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights`](https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights)

The release attaches the **six approved best checkpoints** used for all reported results (`scratchcnn_seed0/1/2` and `resnet18_seed0/1/2`), the manifest `final_model_weights_manifest.json` (filenames, sizes, SHA-256 hashes, model IDs, seeds, epochs, destination paths), `SHA256SUMS` and `WEIGHTS_README.md` (download, verification and loading instructions). The checkpoint files are **not committed to Git history**; `weights/` remains empty in the repository. Last-epoch sensitivity checkpoints and the archived obsolete run are **not** published. See [`docs/model_artifacts.md`](docs/model_artifacts.md) §8–§9.

---

## Source code and tests

- `src/config.py` — environment detection (local/Colab/Kaggle), project/data paths, fixed class mapping, seeds, device selection.
- `src/data.py` — manifest loading, letterbox/normalisation transforms, train augmentation, split utilities, integrity checks.
- `src/models.py` — E0 ScratchCNN and E1 ResNet-18 definitions.
- `src/train.py` — approved `TRAINING_CONFIGS`, config hashing, seeding, training/evaluation loop, checkpoint selection, resumable logging, verification helpers.
- `src/calibration.py` — Stage 7 helpers: NLL/Brier/ECE, temperature fitting, paired bootstrap, selective operating point, AURC, artifact assembly, final audit.
- `src/clip_model.py` — E2 CLIP zero-shot helpers: frozen prompts/hash, preprocessing verification, model revision/weight-hash recording, logit-scale checks, embedding/similarity inference, metrics, prediction validation, confusion-matrix plotting.
- `src/inference_demo.py` — standalone one-image inference demo: verifies frozen calibration files and the E1 checkpoint, applies the exact frozen evaluation transform, returns predicted class, confidence, top-k probabilities and frozen selective-threshold decision; refuses phone-test paths.
- `src/evaluation/` — guarded final-evaluation pipeline: `protocol.py` (frozen identities, manifest/checkpoint/artifact SHA-256 verification), `guards.py` (modes, lexical phone-path guard, symlink rejection, authorization/seed-policy/output guards, no-overwrite), `model_loader.py` (verified checkpoint loading; SHA-256-verified trusted fallback for frozen last checkpoints only), `inference.py` (deterministic inference, schema validation, atomic save), `metrics.py` (classification/calibration/selective metrics), `bootstrap.py` (H1–H4, specimen-cluster sensitivity, decision rules), `run_evaluation.py` (CLI orchestration). See [`docs/evaluation_pipeline.md`](docs/evaluation_pipeline.md).
- `tests/test_training_pipeline.py` — **70/70 checks** (technical: config, models, metrics, manifests/dataset, checkpointing, resume, stale-run isolation); synthetic fixtures only; no phone-test data and no project checkpoints.
- `tests/test_calibration.py` — **318/318 synthetic checks** for Stage 7 helpers; in-memory synthetic arrays only, no real predictions or phone-test data.
- `tests/test_evaluation_pipeline.py` — **127/127 synthetic checks** for the guarded pipeline: safety guards, authorization failure modes, checkpoint verification/rejection paths, schema validation, synthetic inference determinism, bootstrap math, decision rules, cluster bootstrap and protocol constants. Synthetic temporary fixtures only; the real phone-test directory is never touched.

Run from the repository root:

```bash
python3 tests/test_training_pipeline.py     # 70/70 checks
python3 tests/test_calibration.py           # 318/318 checks
python3 tests/test_evaluation_pipeline.py   # 127/127 checks
```

---

## Environments and dependency files

The project used several distinct computational environments. The repository's requirements files describe the **local** environments; the historical Colab training and Stage 7 calibration environments are recorded for provenance.

| File | Purpose | Python | Install |
|---|---|---|---|
| `requirements.txt` | Local base environment (macOS / Apple Silicon, MPS): Stages 1–3, local evaluation helpers, base for E2 and dev files | 3.12.9 | `python3 -m pip install -r requirements.txt` |
| `requirements-clip.txt` | Local E2 CLIP environment: includes `-r requirements.txt` plus the CLIP stack | 3.12.9 | `python3 -m pip install -r requirements-clip.txt` |
| `requirements-dev.txt` | Local notebook development/execution tools: includes `-r requirements.txt` plus IPython/ipykernel/nbformat/nbconvert | 3.12.9 | `python3 -m pip install -r requirements-dev.txt` |
| `requirements-colab.txt` | Observed supplemental package versions of the historical Google Colab training runtime (no `torch`/`torchvision` — those are Colab-provided) | 3.13.18 (observed) | Do **not** install local `requirements.txt` (or its torch pins) into Colab; see Environment D below |

### Environment A — local base (`requirements.txt`)

- macOS 26.6.2, Apple M4, 16 GB RAM, MPS available, CUDA unavailable; Python 3.12.9, torch 2.14.0, torchvision 0.29.0, pillow 13.0.0, pillow-heif 1.9.0, numpy 2.2.6, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.7.2, matplotlib 3.10.7.
- **Purpose:** local base environment for Stages 1–3, local evaluation utilities, the guarded validation dry-run and the single final phone-test evaluation (CPU), notebooks 06 and 07, and as the base for the E2 CLIP and notebook-tooling files. **Install:** `python3 -m pip install -r requirements.txt`. **Expected hardware/backend:** Apple Silicon, MPS available; the final phone evaluation and dry-run were run on CPU (no CUDA locally).
- `pillow-heif==1.9.0` is retained as an optional/legacy dependency for historical HEIC data preparation; it is not imported by the current tracked source code, tests or notebooks.
- **Not for Google Colab:** do not install this file into the preconfigured Colab CUDA runtime — it would attempt to install local `torch==2.14.0` / `torchvision==0.29.0` pins over Colab's CUDA build.

### Environment B — local E2 CLIP (`requirements-clip.txt`)

- Same local Python 3.12.9 / torch 2.14.0 environment, device mps, float32.
- **Purpose:** dependencies for the E2 exploratory CLIP evaluation. **Install:** `python3 -m pip install -r requirements-clip.txt` (includes `-r requirements.txt`).
- Pins: direct `transformers==5.27.0`, `huggingface_hub==2.6.0`, `safetensors==0.8.0`; critical constrained transitives `tokenizers==0.23.3`, `regex==2026.9.10`, `PyYAML==6.0.3`, `tqdm==4.67.3`, `packaging==25.0`, `typing-extensions==4.15.0`, `kernels==0.19.1`. Other unbounded transitives are resolved by pip according to package metadata.
- **Used by:** `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb`. The exact recorded environment is in `experiments/clip/config.json` and `experiments/clip/run_metadata.json`. Pretrained CLIP weights are obtained from the Hugging Face Hub at the pinned revision and are not stored in the repository.

### Environment C — historical Stage 7 calibration environment

- The Stage 7 calibration artifacts in `experiments/calibration/` were generated in a **different local environment** (Jupyter kernel `jupyter-ds`): Python 3.12.9, numpy 2.4.2, pandas 3.0.1, scipy 1.17.1, scikit-learn 1.8.0, torch 2.11.0, torchvision 0.26.0, pillow 12.1.1, matplotlib 3.10.8, MPS available.
- `experiments/calibration/audit_report.json` records the subset Python 3.12.9, numpy 2.4.2, pandas 3.0.1, scipy 1.17.1, scikit-learn 1.8.0, device mps.
- This is a **historical experimental environment**; the calibration artifacts remain frozen, and the current requirements files do **not** claim to recreate that environment exactly. The existing saved artifacts are the authoritative record of the completed experiment (see [Reproducibility and data availability](#reproducibility-and-data-availability)).

### Environment D — Google Colab training environment (`requirements-colab.txt`)

- **Observed Colab runtime** (Stage 4B training; recorded in every run's `config.json` and `experiments/experiment_log.csv`, supplemental versions from notebook 03 output): Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, Tesla T4 (15.64 GB), numpy 2.4.6, pandas 2.2.3, pillow 13.0.0, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0.
- Colab provides its own **preinstalled CUDA-enabled PyTorch** (torch 2.14.1+cu130 / torchvision 0.29.1+cu130), which is why `requirements-colab.txt` deliberately contains **no** `torch`/`torchvision` pins and cannot replace the CUDA stack.
- **Do not install the local `requirements.txt` into an existing Colab runtime:** it pins macOS/MPS-oriented torch 2.14.0 / torchvision 0.29.0 and would attempt to replace the preinstalled CUDA PyTorch; it may also downgrade/upgrade other preinstalled packages.
- **Verify the installed CUDA/PyTorch versions before training**, for example:
  ```bash
  python --version
  python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available(), torch.version.cuda)"
  ```
  Expected: Python 3.13.18; torch 2.14.1+cu130; torchvision 0.29.1+cu130; `cuda.is_available()` True; CUDA 13.0.
- Installing supplemental Colab packages could alter preinstalled dependencies; install only a package that is actually missing, at its observed version, never torch/torchvision from local pins, and re-check the runtime versions afterwards. `requirements-colab.txt` does not reproduce a clean Colab environment solely by itself — the GPU stack is externally provided by Colab and may change.

### Jupyter kernel selection

- Notebooks `01`, `02`, `03`, `05`, `06` and `07` use the `python3` kernel (the active project Python environment; notebook 05 additionally checks exact environment versions and stops on mismatch).
- Notebook `04` uses the `jupyter-ds` kernel (the historical Stage 7 analysis environment described above).
- Using an incorrect kernel can result in missing packages or environment-version mismatches; select the kernel matching the environment section above. Kernel installation paths are machine-specific and are not prescribed here.

**Determinism:** seeds, configs, splits and bootstrap RNG are fixed; saved predictions and artifacts make Stages 6–7 exactly reproducible. GPU training on Colab is not bit-deterministic; exact reproduction of the reported numbers relies on saved checkpoints and `val_predictions.csv`.

---

## Reproducing available stages

All commands below are run from the repository root unless stated otherwise. They are the verified entry points for the current repository structure.

- **Tests (no phone data, no project checkpoints):** after installing the local base environment (`python3 -m pip install -r requirements.txt`):
  ```bash
  python3 tests/test_training_pipeline.py
  python3 tests/test_calibration.py
  python3 tests/test_evaluation_pipeline.py
  ```
  The suites use synthetic/dummy tensors and temporary fixtures; they do not access `data/test_phone/` and do not evaluate project checkpoints.
- **Stage 7 calibration artifacts (from saved validation predictions; no checkpoints, no inference):** open `notebooks/04_Calibration_and_Selective_Prediction.ipynb` using the `jupyter-ds` kernel (historical Stage 7 analysis environment; see [Environments and dependency files](#environments-and-dependency-files)) and run all cells, or (in a clean copy **without** `experiments/calibration/decisions.json`) run the nbconvert command below with the local notebook tooling installed from `requirements-dev.txt`:
  ```bash
  python3 -m nbconvert --to notebook --execute --inplace notebooks/04_Calibration_and_Selective_Prediction.ipynb
  ```
  In the current tree the notebook intentionally raises `FileExistsError` because `experiments/calibration/decisions.json` is already frozen; move/rename frozen decisions explicitly before re-running. Required inputs: the six `experiments/runs/<run_id>/{val_predictions.csv, config.json, run_status.json}` files and `data/manifests/val.csv`.
- **Stage 3 split / preprocessing (requires local `data/raw/`):** with the gitignored raw images present at `data/raw/` matching the manifests:
  ```bash
  python3 -m nbconvert --to notebook --execute --inplace notebooks/02_Preprocessing_and_Splitting.ipynb
  ```
  This regenerates `train.csv`, `val.csv` and `split_info.json` and runs the 29 integrity checks (about one minute; all 1,146 view images are hashed).
- **Training (Stage 4B; requires raw data, GPU and Colab):** manual, in Google Colab with GPU runtime, following the instructions at the top of `notebooks/03_Training_Runs.ipynb`. Raw training images must exist at `data/raw/` inside the cloned repository or at `MyDrive/deep-learning-domain-shift/data/raw/`; completed runs are skipped and results are written under `MyDrive/deep-learning-domain-shift/experiments/`.
- **E2 CLIP validation evaluation (exploratory; no E0/E1 checkpoints):** install the local E2 environment with `python3 -m pip install -r requirements-clip.txt`, then open `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb` using the `python3` kernel in local Jupyter/VS Code and run all cells. It loads `openai/clip-vit-base-patch32` at the pinned revision (from local cache or the Hugging Face Hub), reads `data/manifests/val.csv` and the 229 validation images under `data/raw/`, verifies prompts/preprocessing/logit scale, and writes the five artifacts to `experiments/clip/`. It does not access the phone test set.
- **Phone test set validation (notebook 01):** read-only; reads `data/test_phone/` and `SHA256SUMS`, writes no files. Run only if test-set integrity needs re-checking; it does not run inference.
- **Validation-only dry-run of the guarded pipeline (already executed; no phone data):** documented in [`docs/evaluation_pipeline.md`](docs/evaluation_pipeline.md) §8. It verifies 18 frozen artifacts, re-runs deterministic inference on the 229 web validation images with the six best checkpoints, compares against frozen artifacts and writes to `results/dry_run_validation/`. The existing output directory is non-empty, so a re-run is refused unless a fresh output location is used. It does not touch `data/test_phone/`.
- **Final phone-test evaluation (Stage 13B; already executed once — do not re-run):** the single authorized execution is recorded in [`docs/final_experiment_protocol.md`](docs/final_experiment_protocol.md) §10 and [`docs/evaluation_pipeline.md`](docs/evaluation_pipeline.md) §12. The invocation requires the explicit phone mode, `--i-authorize-phone-final-evaluation`, `--seed-policy seed_averaged_metrics` and a user-supplied `DSSC_PHONE_EVAL_AUTHORIZATION` token (never stored or logged); the output guards refuse a second run. Phone-test results must not be regenerated or used for tuning.
- **Notebooks 06 and 07:** open with the local `python3` kernel and run all cells; both read only saved artifacts (`val_predictions.csv`, calibration/CLIP artifacts, `predictions/*.csv`, `results/final_phone_evaluation/*`) and require neither checkpoints nor inference nor phone-image access.
- **Inference demo (notebook 08 / CLI; requires the downloaded E1 checkpoint):** open `notebooks/08_Inference_Demo.ipynb` with the `python3` kernel and run all cells, or run from the repository root:
  ```bash
  python3 -m src.inference_demo --image demo/synthetic_demo_input.png --run-id resnet18_seed0 --top-k 5
  ```
  It runs only on the single input image passed via `--image` (the included synthetic smoke-test image, or your own new image outside `data/test_phone/`); it does not access the phone test set, train models or modify checkpoints.

---

## Reproducibility and data availability

- **Raw web training images are NOT stored in GitHub** (`data/raw/`, ≈ 1.1 GB, gitignored). The public manifests contain source page URLs, original URLs where recorded (958/1,146 in the final manifest; 53 Open Images Step 1c original-size URLs are recorded in `step2b_download_log_openimages.csv`; 135 Commons Step 1c records have no direct original download URL and can only be re-obtained via the recorded Commons source page, SHA-256 and dimensions), attribution and SHA-256 hashes, so the images can be re-obtained manually and verified, but there is no automated download script in the repository. Notebooks 02 and 03 require `data/raw/` locally. Metadata gaps are listed in [`docs/dataset_provenance_errata.md`](docs/dataset_provenance_errata.md).
- **Model checkpoints are NOT stored in GitHub history.** The six approved `best_model.pt` files (ResNet-18 ≈ 44.8 MB each, ScratchCNN ≈ 1.58 MB each; ≈ 139 MB total) are published as assets in the GitHub Release [`final-model-weights`](https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights) with `final_model_weights_manifest.json`, `SHA256SUMS` and `WEIGHTS_README.md`; `weights/` remains empty in the repository. A verified local backup archive also exists outside the repository (`../checkpoint_backup_stage13a1/`, archive SHA-256 `86fd2672e794676daae79e5d7e85243f5c786c9ff8e61ebd476b050e93833808`, 15 files, 12 checkpoints) — it is a **same-disk** copy, not an independent off-device backup. Last-epoch sensitivity checkpoints are not published. See [`docs/model_artifacts.md`](docs/model_artifacts.md) §8–§9.
- **Small artifacts ARE stored in `experiments/`:** six run metadata files and `val_predictions.csv` per run, `experiment_log.csv`, the seven Stage 7 calibration artifacts, and the five E2 CLIP artifacts (`experiments/clip/`); these are the source of truth for all validation numbers. Training checkpoints (`*.pt`) and the archived obsolete run (`experiments/runs_archive/`) are gitignored. Pretrained CLIP weights are not stored in the repository; they are loaded from the Hugging Face Hub model `openai/clip-vit-base-patch32` at the recorded revision.
- **The frozen phone test set IS in the repository** (`data/test_phone/`, 200 sanitized JPEGs + manifest + `SHA256SUMS`, locked by tag `test-set-lock`); it was not modified by the evaluation.
- **Phone-test predictions and results ARE saved and verified:** `predictions/` contains 8 CSV files (6 primary best-checkpoint runs × 200 rows + 2 last-epoch runs × 200 rows); `results/final_phone_evaluation/` contains the final metrics, H1–H4 results, verification report (55/55 checks PASS), metadata and 10 figures; `results/dry_run_validation/` contains the validation-only pipeline dry-run. Every reported phone-test number is derivable from these saved predictions.
- **E2 exploratory CLIP evaluation is complete on web validation only** (`experiments/clip/`); no CLIP phone-test evaluation has been done, and no phone-domain conclusions are drawn.

### Public vs excluded data and artifacts

- **Public in the repository:** source code, configs, pinned requirements, dataset manifests (web source licenses/URLs/hashes; no raw web images), frozen phone test set (`data/test_phone/`: 200 sanitized JPEGs + manifest + `SHA256SUMS`), validation predictions and frozen calibration/CLIP artifacts, saved phone-test predictions (`predictions/`), final evaluation outputs (`results/final_phone_evaluation/`), dry-run outputs, notebooks, reports (validation summary, final phone report, final project report PDF, failure gallery), presentation (PPTX/PDF), and the synthetic demo input. The frozen phone test set remains at tag `test-set-lock` and is unchanged.
- **Public via GitHub Release `final-model-weights`:** the six approved E0/E1 best checkpoints with manifest, SHA256SUMS and loading instructions (not in Git history).
- **Excluded / not public:** raw web training images (`data/raw/`, ≈ 1.1 GB, re-obtainable via manifests and hashes per the provenance errata), private HEIC originals, last-epoch checkpoints, archived obsolete runs (`experiments/runs_archive/`), the local same-disk backup archive, internal working/audit and handoff documents kept outside the repository, and any credentials/tokens (none are stored in the repository). Pretrained CLIP weights are obtained from the Hugging Face Hub at the pinned revision and are not stored in the repository.

---

## Data sources and licenses

Training data (1,146 images) comes from **Open Images V7** (585 images, 8 boxable classes, CC BY 2.0, cropped images) and **Wikimedia Commons** (561 images, all 10 classes: CC BY-SA 361, CC BY 101, CC0 66, public domain 33); no Fruits-360 or other sources were used. Per-image source, author, licence, licence URL, attribution string, source page URL and original URL (where recorded) are stored in `data/manifests/step2_final_manifest.csv` and preserved in `train.csv` / `val.csv`, with documented metadata gaps: 46 Commons records have an empty `license_url` (33 public domain, 4 CC0 and 9 attribution-required CC BY / CC BY-SA records); 6 Commons records have an empty `author` (their `attribution` string contains a literal `nan`); the 188 Step 1c records lack original URL/dimensions and `phash_view` in the final manifest (135 Commons Step 1c records have no direct original download URL; 53 Open Images Step 1c URLs are in `step2b_download_log_openimages.csv`). Raw training images are not redistributed in the repository (`data/raw/` is gitignored). Attribution strings must be preserved when results are reported; Open Images crops (CC BY 2.0) indicate modification, and Commons CC BY-SA images are only resized on the fly for model input. See [`docs/dataset_provenance_errata.md`](docs/dataset_provenance_errata.md) for the full list of caveats and potential compliance concerns (no legal conclusions are drawn there).

---

## Labeling rules (reference)

The same 10 class definitions and class IDs apply to the phone test set and to all training images.

- **Valid image:** a photograph of raw, whole, unprocessed produce of the target class; target clearly visible and identifiable; multiples of the same class allowed; no illustration, drawing, cartoon, logo, packaging-only shot, screenshot, or processed/cooked/sliced dish; no second class prominently visible. Ambiguous species/colour identity is rejected rather than guessed.
- **Mixed-class images:** rejected (market stalls, fruit bowls, mixed crates), even if the target class is present.
- **Ambiguous training cases:** clementines, tangerines, mandarins, pomelos, grapefruits rejected from `orange`; limes from `lemon`; chili/habanero/paprika peppers from `bell_pepper`; zucchini/courgette/squash from `cucumber`; shallots/scallions/garlic from `onion`; cooked/pickled/peeled/sliced produce rejected. Unripe/green specimens (green tomatoes, green bananas) remain in their botanical class when clearly identifiable.
- **Phone test set ambiguous-label decisions (fixed before the freeze):** elongated sweet peppers `bell_pepper_s3_lamp` and `bell_pepper_s3_daylight` remain `bell_pepper` (class defined as sweet peppers *Capsicum annuum*, not only blocky shapes; chili/hot peppers excluded); `lemon_s2_flash` (orange-yellow Meyer-type lemon) stays `lemon`; `orange_s4_dim` (yellow-orange orange) stays `orange`; ripeness/colour variation keeps the botanical class; only single-specimen photos are included. Labels are never changed after the freeze.
- **Dataset QC:** decoding of every downloaded view file at its full stored resolution (0 decode errors across 1,146 files), second visual QC, exact SHA-256 duplicate removal, pHash near-duplicate grouping (≤ 8 bits share a `group_id`; 9–14 bits reviewed manually), and leakage checks against the frozen phone test set (SHA-256 and pHash) — all recorded in `data/manifests/` (`step2_rejected_audit.csv`, `step2_summary.json`, `split_info.json`).
