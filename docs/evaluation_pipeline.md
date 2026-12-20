# Guarded Evaluation Pipeline (Stage 12)

**Date:** 2026-12-21
**Package:** `src/evaluation/`
**Protocol:** [`docs/final_experiment_protocol.md`](final_experiment_protocol.md) (`final_experiment_freeze_v1.0_2026-12-21`)
**Status:** implemented and validated with a **validation-only dry-run**; Stage 13A preflight completed. Seed policy **APPROVED** (`seed_averaged_metrics`), last-epoch and specimen-cluster sensitivities **APPROVED** (secondary). **Stage 13B (2026-12-21): the single guarded phone-test final evaluation was explicitly authorized and executed once — status COMPLETED (§12).**

---

## 1. Architecture

| Module | Responsibility |
|---|---|
| `src/evaluation/protocol.py` | Frozen identities: dataset version, manifest SHA-256, config hashes, checkpoint paths/SHA-256/sizes/epochs, frozen calibration/CLIP/protocol artifact SHA-256, bootstrap constants; `verify_frozen_artifacts`, `get_frozen_run_params` (reads frozen `T*`/`τ` only after hash verification). |
| `src/evaluation/guards.py` | Dataset modes (`validation_dry_run` default; `phone_final_evaluation` guarded), lexical phone-path guard, symlink rejection, authorization-token check, explicit seed-policy requirement, output-directory guards, no-overwrite preparation. |
| `src/evaluation/model_loader.py` | Verified E0/E1 loading (`weights_only=True`, SHA-256/size/metadata/head-shape/param-count checks, strict `load_state_dict`), and artifact-only verification of the frozen exploratory E2 reference. |
| `src/evaluation/inference.py` | Mode-specific manifest loading, `EvaluationImageDataset`, deterministic inference (`model.eval()`, `torch.inference_mode()`, no augmentation), prediction schema and validation, atomic no-overwrite save. |
| `src/evaluation/metrics.py` | Fixed-threshold selective metrics, full metric set (classification, calibration before/after frozen `T*`, confusion matrices, per-class metrics, reliability bins, AURC) reusing `src/calibration.py` definitions. |
| `src/evaluation/bootstrap.py` | Pre-registered bootstrap procedures: H1 independent domain drop, H2 paired model comparison, H3b calibration transfer, H4 selective gain (boundary convention + degeneracy rule), specimen-cluster sensitivity, decision rules. |
| `src/evaluation/run_evaluation.py` | CLI orchestration: validation dry-run (`run_validation_dry_run`), guarded phone mode (`run_phone_final_evaluation`), comparison with frozen artifacts, bootstrap smoke check. |
| `tests/test_evaluation_pipeline.py` | 127 synthetic checks (safety guards, checkpoint rejection paths, schema/NaN/shape validation, deterministic inference, bootstrap math, decision rules, cluster bootstrap, protocol constants). |

Reused frozen utilities (not duplicated): `src/data.py` (`build_eval_transform`, `verify_sha256sums`), `src/models.py` (architectures), `src/calibration.py` (softmax, NLL, Brier, ECE binning, classification metrics, selective macro-F1, AURC, `bootstrap_index_matrix`, `paired_bootstrap_nll_delta`, `paired_bootstrap_ece_delta`), `src/train.py` (atomic writes).

**E2 (CLIP, exploratory):** the confirmatory pipeline does not load or run CLIP. The dry-run only verifies the frozen E2 artifacts (`config.json`, `run_metadata.json`, `metrics.json`, `val_predictions.csv`, prompts, preprocessing record, logit scale) — 27 checks. Any E2 phone-test evaluation would require a separate dated amendment.

---

## 2. Dataset modes and safety guards

| Mode | Default? | Dataset | Authorization |
|---|---|---|---|
| `validation_dry_run` | **Yes** (`DEFAULT_DATASET_MODE`) | `data/manifests/val.csv` (SHA-256 verified = `4582ace7…`) + 229 web validation images (`view_path` under `data/raw/`) | none needed |
| `phone_final_evaluation` | No | `data/test_phone/manifest.csv` (SHA-256 verified = `3d2f8427…`) + 200 photos; per-file `sanitized_sha256` verified; `SHA256SUMS` checked if present | **all of:** `--mode phone_final_evaluation`, `--i-authorize-phone-final-evaluation`, environment variable `DSSC_PHONE_EVAL_AUTHORIZATION` (non-empty, ≥12 chars, user-supplied, never stored/logged), explicit `--seed-policy` (approved: `seed_averaged_metrics`; no automatic default) |

**Guard behaviour (fail-closed):**

- Invalid mode strings are rejected (`GuardError`); there is no implicit fallback between validation and phone datasets.
- **Validation mode:** every candidate path (dataset root, manifest, every image path in the manifest, output directories) is rejected lexically if any path component is `test_phone`, or if it equals/is inside `<repo>/data/test_phone` (checked via `os.path.abspath` — no filesystem access to the phone directory). Symlinks are rejected; the resolved path is re-checked for non-symlink validation paths. The check runs **before** opening any file.
- **Phone mode:** the authorization check runs **before** the dataset path is returned. The phone dataset root is fixed to `<repo>/data/test_phone`; every image path must resolve inside it (`validate_phone_image_path`). The manifest hash and each image's `sanitized_sha256` are verified before inference.
- **Output guards:**
  - `validation_dry_run` defaults to `results/dry_run_validation/` (predictions in `results/dry_run_validation/predictions/`); it refuses any output inside the repository `predictions/`, any path containing `phone_final`, or any phone-test path.
  - `phone_final_evaluation` defaults to `predictions/` and `results/final_phone_evaluation/`; it refuses any path inside `results/dry_run_validation/` or the phone test directory.
  - `prepare_output_dir` refuses to reuse a non-empty directory, and `save_prediction_frame` refuses to overwrite an existing prediction file.
- **No phone directory inspection for guard verification:** guards are purely path-level; the dry-run and tests never list, stat, hash or open `data/test_phone/`.
- The authorization token is never embedded in source code; the code only checks its presence/length in the environment.

---

## 3. Model loading (E0/E1)

`model_loader.load_e0_e1_model(project_root, run_id, checkpoint_kind="best"|"last", device="cpu")`:

1. Resolves the frozen entry in `protocol.FROZEN_RUNS` (path, SHA-256, size, epoch).
2. Verifies file existence, byte size and SHA-256 (fail → `ModelVerificationError`).
3. `torch.load(..., map_location="cpu", weights_only=True)` for `best_model.pt`. `last_checkpoint.pt` payloads contain NumPy objects (optimizer/RNG/history state) that the weights-only unpickler rejects, so for `checkpoint_kind="last"` only — and only **after** the SHA-256 and size have been verified against the frozen protocol — the loader falls back to `weights_only=False` and records `load_mode` in the loaded-model metadata. Verified in Stage 13A: 6/6 best checkpoints use `weights_only=True`; 6/6 last checkpoints use the SHA-256-verified fallback.
4. Verifies checkpoint metadata: `model`, `seed`, `config_hash`, `dataset_version = train-693c32d1_val-4582ace7`, best `epoch` (or `completed_epoch`/`total_epochs` for `last_checkpoint.pt`); for real runs cross-checks `run_status.json` (`status == completed`, best epoch, `val_macro_f1`).
5. Verifies the classifier head shape encodes exactly the 10 frozen classes (`classifier.2.weight [10, 256]` for E0; `fc.weight [10, 512]` for E1), builds the approved architecture (`pretrained_resnet=False` — no download), checks parameter count (391,466 / 11,181,642), loads with `strict=True` (must report no missing/unexpected keys), sets `eval()`.

All six `best_model.pt` checkpoints and E2 reference were already verified in Stage 9.8 (`docs/model_artifacts.md`) and were loaded again in the dry-run.

---

## 4. Preprocessing

- E0/E1: `inference.build_eval_transform_for_protocol("letterbox224_imagenet_v1")` → `src/data.py::build_eval_transform()` (RGB → `LetterboxResize(224)` → `ToTensor()` → ImageNet normalisation). No augmentation, no alternative preprocessing IDs accepted.
- E2: official CLIP preprocessing is recorded in the frozen E2 artifacts and verified in the E2 reference check; it is not applied by the confirmatory pipeline.

---

## 5. Prediction schema

Each `<run_id>.csv` contains 229 rows (validation) or 200 rows (phone, in manifest order) with columns:

| Group | Columns |
|---|---|
| Identity/labels | `image_id`, `true_label`, `predicted_label`, `confidence` (max uncalibrated softmax) |
| Logits (float32) | `logits_0 … logits_9` |
| Probabilities (float64 softmax of logits) | `prob_0 … prob_9` |
| Calibrated (frozen `T*`) | `calibrated_prob_0 … calibrated_prob_9`, `calibrated_confidence` |
| Selective (frozen τ) | `accepted` (= `confidence >= frozen_threshold_tau`, primary uncalibrated confidence) |
| Provenance | `model_id`, `seed`, `checkpoint_epoch`, `temperature`, `frozen_threshold_tau`, `dataset_version`, `checkpoint_sha256`, `preprocessing_id` |

`validate_prediction_frame` enforces: all columns present, expected row count, unique `image_id`, finite logits/probabilities, probabilities in `[0,1]` and rows summing to 1 (max deviation ≤ 1e-6), labels in `0..9`, `predicted_label == argmax(logits) == argmax(prob) == argmax(calibrated_prob)` (temperature invariance), `confidence == max(prob)`, calibrated confidence consistency, `accepted == (confidence >= τ)`, constant provenance fields, valid 64-hex checkpoint SHA-256.

---

## 6. Metrics

`metrics.compute_prediction_metrics(frame, temperature, threshold_tau, secondary_threshold_tau)` returns JSON-safe metrics built with frozen conventions:

- **Baseline:** accuracy, macro precision/recall/F1, weighted F1, NLL (natural log), multiclass Brier, ECE15/ECE10/ECE20 (binning `linspace(0,1,B+1)`, `searchsorted(side="right")-1`, clipped; empty bins skipped), mean/median confidence.
- **Calibrated (frozen `T*`, not refitted):** same metric block on `softmax(logits/T*)`; asserts argmax and accuracy/Macro-F1 unchanged exactly; delta NLL/ECE/Brier.
- **Per-class precision/recall/F1/support** over fixed labels 0..9 (`zero_division=0`); **confusion matrix** raw and row-normalised; **reliability rows** (15 bins before/after).
- **Selective at fixed τ** (`selective_at_fixed_threshold`, no threshold computation): coverage, n_accepted, ties at τ, selective accuracy/risk, full-coverage accuracy, selective gain, selective Macro-F1, accepted per class, AURC (`aurc_prereg`, tie-aware step). Empty accepted set → NaN selective accuracy/risk/gain/F1, coverage 0. Secondary temperature-scaled operating point uses frozen secondary τ.
- **Invariants:** accuracy/Macro-F1 change exactly 0 under temperature scaling.

---

## 7. Bootstrap implementation (`src/evaluation/bootstrap.py`)

Constants: `B = 10,000`, `numpy.random.default_rng(2026)`, percentile `[2.5, 97.5]` with `method="linear"`, fixed labels 0..9 with `zero_division=0`.

| Function | Procedure |
|---|---|
| `independent_index_matrices(n_val, n_phone, B, 2026)` | Two independent matrices drawn sequentially from one `default_rng(2026)` (validation first, then phone). |
| `paired_bootstrap_*` (H2, H3b, H4) | One matrix (`bootstrap_index_matrix`, same as Stage 7 H3a); same indices for both models and all seeds. |
| `cluster_expanded_index_matrix(cluster_ids, B, 2026)` | Specimen-cluster bootstrap: sample clusters with replacement, include all members (requires equal-size clusters; frozen design 50 × 4 = 200). |
| `independent_bootstrap_domain_drop(...)` | **H1:** seed-averaged `MacroF1_val − MacroF1_phone`; per-seed point + CI; classification supported/contrary/inconclusive; `h1_overall` fully/partially/not supported; optional `cluster_labels` for specimen-cluster sensitivity. |
| `paired_bootstrap_model_comparison(...)` | **H2:** seed-averaged `MacroF1(E1) − MacroF1(E0)`; per-seed Δ + CI; seed heterogeneity; secondary accuracy difference CI and per-class F1 difference CIs; optional `cluster_labels`. |
| `paired_bootstrap_calibration_transfer(...)` | **H3b:** per run NLL/ECE15/Brier/accuracy deltas with paired bootstrap, frozen `T*`; classification improved/worsened/no detectable change; accuracy delta 0 by construction. Reuses `paired_bootstrap_nll_delta` and `paired_bootstrap_ece_delta` from `src/calibration.py`. |
| `paired_bootstrap_selective_gain(...)` | **H4:** seed-averaged `SA(τ) − FA`; boundary convention `SA=0` if a resample's accepted set is empty (no iteration dropped); per-seed coverage/Δ/B0; degeneracy rule `B0 ≥ 1%` for any seed or observed coverage 0 → "not estimable / inconclusive at tau (degenerate coverage)"; optional `cluster_labels`. |

`evaluate_phone_predictions(...)` in `run_evaluation.py` assembles H1, H2, H3b (per run + descriptive by-model means), H4 primary and secondary, and (when specimen labels are present) the specimen-cluster sensitivity block (approved secondary analysis). It is exercised with synthetic frames in tests and was executed **exactly once** on the phone test set in Stage 13B (see §12).

**Last-epoch sensitivity (approved secondary analysis, Stage 13A):** `last_epoch_validation_runs(...)` evaluates the six `last_checkpoint.pt` files on the 229 web-validation images (validation-only, no phone access) and verifies that each epoch-5 validation Macro-F1 reproduces the frozen `history.csv` epoch-5 value (Stage 13A: all six match, max |diff| 1.1e-16); `last_epoch_sensitivity_analysis(...)` runs the same independent bootstrap as H1 on last-epoch validation and phone predictions. In `run_phone_final_evaluation(..., include_last_epoch_sensitivity=True)`, runs whose `last_checkpoint.pt` state_dict is identical to `best_model.pt` (`scratchcnn_seed0/1/2`, `resnet18_seed0`) reuse the best predictions (recorded as `weights_identical_to_best = true`, `reused_best_predictions = true`, no duplicate inference); `resnet18_seed1` and `resnet18_seed2` (best epoch 4, last epoch 5) are evaluated separately and saved as `<run_id>_last.csv`. Results are stored under `last_epoch_sensitivity` in `final_evaluation_results.json`; they never replace the primary H1.

---

## 8. Validation-only dry-run (executed)

**Command (run from the repository root):**

```bash
python3 -m src.evaluation.run_evaluation --mode validation_dry_run --device cpu --batch-size 32
```

**What it does:** verifies 18 frozen artifact hashes; resolves the default mode `validation_dry_run`; loads `data/manifests/val.csv` (229 rows, SHA-256 verified); loads all six verified `best_model.pt` checkpoints; re-runs deterministic inference on the 229 web-validation images; builds prediction frames; validates them; saves them to `results/dry_run_validation/predictions/<run_id>.csv`; compares labels, logits, probabilities, metrics, calibration and selective operating points with the frozen Stage 6/7 artifacts; checks the frozen E2 reference; runs the synthetic bootstrap smoke check.

**Actual result (2026-12-21, local Python 3.12.9 / torch 2.14.0, CPU, batch 32):**

- Overall status: **PASS**.
- Frozen artifact verification: **18/18** SHA-256 match.
- Per-run verification: **33/33 checks PASS for each of the 6 runs** (198 checks): 229 rows, same image order, identical true and predicted labels, identical checkpoint epoch; observed max |logit diff| 3.3e-06 – 2.05e-05; max |probability diff| 5.5e-07 – 4.2e-06; max |metric diff| vs frozen artifacts 4.0e-08 – 2.0e-07 (tolerances: logit/prob 1e-3, metric 1e-4). All classification, calibration (before/after frozen `T*`) and selective metrics (frozen τ) match the frozen artifacts; temperature invariant holds (accuracy/Macro-F1 change exactly 0).
- E2 frozen reference check: **27/27 PASS** (model id, revision, weight SHA-256/size, prompts + hash, official preprocessing record, logit scale, 229 rows, `argmax(sim)` predictions, logits = similarity × exp(logit_scale), metrics recomputed from `val_predictions.csv` equal `metrics.json`). No CLIP inference, no download.
- Bootstrap smoke check (synthetic arrays only): **16/16 PASS** (fast macro-F1 = sklearn; H1/H2 exact known cases and decision rules; H3b zero-delta and improved/worsened cases; H4 gain, boundary convention, degeneracy rule; cluster expansion).
- **Outputs written (validation-only dry-run, clearly separate from the final evaluation):**
  - `results/dry_run_validation/predictions/{scratchcnn_seed0,scratchcnn_seed1,scratchcnn_seed2,resnet18_seed0,resnet18_seed1,resnet18_seed2}.csv`
  - `results/dry_run_validation/validation_metrics.json` (full metric set per run)
  - `results/dry_run_validation/dry_run_verification.json` (all checks, observed diffs, CLIP reference, bootstrap smoke)
  - `results/dry_run_validation/run_metadata.json` (mode, dataset, frozen verification, environment, outputs)
- `predictions/` and `results/final_phone_evaluation/` remain empty/absent; no frozen validation artifact (`experiments/runs/*/val_predictions.csv`, calibration artifacts) was modified.
- The dry-run refuses to reuse a non-empty output directory; re-running requires a fresh/empty directory or explicitly moving the old dry-run output.
- **Historical note (Stage 13A):** the existing dry-run outputs were produced before the Stage 13A approval metadata update and are intentionally not rewritten (their `run_metadata.json` records the then-current status string). The validation verification results are unaffected by the approval/sensitivity changes.

---

## 9. Final evaluation command — executed once in Stage 13B (historical invocation form)

> **Historical note:** this command was executed **exactly once** in Stage 13B (2026-12-21) after explicit user authorization of the single phone-test evaluation (result recorded in §12). The guard mechanisms remain in force; any re-run is blocked by the non-empty output guard. The token is supplied by the user at run time via the environment and is never stored or logged. The command below is kept as the documented invocation form.

```bash
# Executed once in Stage 13B after explicit user authorization; re-run refused by the non-empty output guard
DSSC_PHONE_EVAL_AUTHORIZATION='<user-supplied authorization phrase, >= 12 chars>' \
python3 -m src.evaluation.run_evaluation \
  --mode phone_final_evaluation \
  --i-authorize-phone-final-evaluation \
  --seed-policy seed_averaged_metrics \
  --include-last-epoch-sensitivity \
  --device cpu --batch-size 32
```

- Fails closed without: the phone mode value, the explicit flag, the non-empty environment token, and an explicit `--seed-policy seed_averaged_metrics` (approved in Stage 13A; still explicit, no automatic default). Without them the command exits with `GuardError` before any phone path is resolved.
- Default outputs: predictions in `predictions/<run_id>.csv` (plus `<run_id>_last.csv` if `--include-last-epoch-sensitivity` is passed); results in `results/final_phone_evaluation/{run_metadata.json, phone_metrics.json, final_evaluation_results.json}` (H1, H2, H3b, H4 primary/secondary, specimen-cluster sensitivity). Existing non-empty output directories cause refusal (no overwrite / no second evaluation).
- Before running, verify test-set integrity manually (`git diff --quiet test-set-lock -- data/test_phone`, `shasum -a 256 -c SHA256SUMS` → 201 OK) and check the checkpoint backup/Release state.

---

## 10. Tests and verification

```bash
python3 tests/test_evaluation_pipeline.py   # 127/127 checks PASS (synthetic only)
python3 tests/test_training_pipeline.py     # 70/70 checks PASS (existing)
python3 tests/test_calibration.py           # 318/318 checks PASS (existing)
```

`tests/test_evaluation_pipeline.py` covers: default mode, invalid mode rejection, phone-path lexical detection, symlink rejection, phone-mode authorization failures (flag/token/seed policy), output-directory guards, no-overwrite, checkpoint hash/size/architecture/class-count/metadata rejection, last-checkpoint SHA-verified trusted fallback (and refusal of the fallback for `best`), deterministic inference, NaN/Inf/shape/probability-sum/label/argmax/accepted validation, metrics vs Stage 7 operating point, fixed-threshold empty-set behaviour, H1/H2/H3b/H4 synthetic math and decision rules, boundary convention and degeneracy rule, cluster bootstrap (equal/unequal sizes, 50 × 4 phone design, whole-cluster/class preservation, determinism), last-epoch sensitivity synthetic assembly, phone-assembly synthetic check, protocol constants (approved seed policy and secondary statuses). All fixtures are synthetic temporary files; the real phone-test directory is never touched.

**Safety verification for Stage 11–12 (state at the end of Stage 12; superseded by the Stage 13B execution record in §12):** no command listed the phone-test directory or read any phone-test file; `git status --porcelain -- data/test_phone` and `-- data/manifests` are empty; `data/test_phone/` is untouched; the dry-run metadata records `phone_test_accessed = false`; no phone-test predictions, metrics or outputs exist.

---

## 11. Stage 13A preflight update (2026-12-21)

- Seed policy approved: `SEED_POLICY_STATUS = approved`, `SEED_POLICY = seed_averaged_metrics`; secondary analyses approved: `LAST_EPOCH_SENSITIVITY = approved`, `SPECIMEN_CLUSTER_SENSITIVITY = approved`; `E2_PHONE_EVALUATION = not_approved`; `PHONE_TEST_ACCESS = not_authorized`.
- All 12 E0/E1 checkpoints (6 best + 6 last) re-verified: sizes, SHA-256, metadata, strict state_dict loading; last checkpoints load via the SHA-256-verified trusted fallback (`weights_only=False`), best via `weights_only=True`.
- Last-epoch validation check (web validation only): all six last-epoch Macro-F1 values reproduce `history.csv` epoch 5 (max |diff| 1.1e-16); last-epoch state_dict is identical to best for `scratchcnn_seed0/1/2` and `resnet18_seed0`, and differs for `resnet18_seed1/2`.
- Test suites: evaluation pipeline 127/127 PASS, training pipeline 70/70 PASS, calibration 318/318 PASS.
- No phone-test access occurred; the existing dry-run outputs were not overwritten.

---

## 12. Stage 13B execution record — single guarded phone-test evaluation (2026-12-21)

- **Command executed once** (token supplied via `DSSC_PHONE_EVAL_AUTHORIZATION`, redacted here and never stored/logged):

```bash
DSSC_PHONE_EVAL_AUTHORIZATION='<redacted>' python3 -m src.evaluation.run_evaluation \
  --mode phone_final_evaluation --i-authorize-phone-final-evaluation \
  --seed-policy seed_averaged_metrics --include-last-epoch-sensitivity \
  --device cpu --batch-size 32
```

- **Result:** `Selected dataset mode: phone_final_evaluation`; `phone_test_accessed=True`; `Phone final evaluation status: COMPLETED`; runtime ≈ 87 s on CPU.
- **Integrity:** manifest SHA-256 `3d2f8427…`; 200 file hashes verified; `SHA256SUMS` 201 OK / 0 bad; 18/18 frozen artifacts; 12/12 checkpoints; 200/200 images decoded without error.
- **Outputs written by the pipeline:** `predictions/<run_id>.csv` (6 primary runs, 200 rows each = 1,200 predictions) + `predictions/resnet18_seed1_last.csv`, `predictions/resnet18_seed2_last.csv` (last-epoch sensitivity for the two differing checkpoints; the other four last checkpoints are weight-identical to best and reuse best predictions); `results/final_phone_evaluation/{final_evaluation_results.json, phone_metrics.json, run_metadata.json}`.
- **Derived post-evaluation artifacts:** `results/final_phone_evaluation/{verification_report.json, verification_report.json.sha256, dataset_summary.json, phone_manifest_metadata.csv, web_validation_reference.json, last_epoch_sensitivity/{last_epoch_phone_metrics.json, validation_predictions/resnet18_seed{1,2}.csv}, figures/*.png}`; `notebooks/07_Final_Domain_Shift_Analysis.ipynb`; `reports/final_phone_evaluation_report.md`.
- **Independent verification:** `verification_report.json` — 55/55 checks PASS (8 prediction files validated; metrics and H1/H2/H3b/H4, cluster and last-epoch bootstrap results recomputed from saved predictions and matched within tolerance 1e-6; max observed numeric difference 3.08e-08 from float32 CSV round-trip).
- **Schema note:** in `final_evaluation_results.json`, the hypothesis block is nested as `hypotheses.hypotheses.{H1,H2,H3b,H4}` with `hypotheses.sensitivity_specimen_cluster` alongside (pipeline output structure interpreted consistently in verification/notebook/report; no results altered).
- **Frozen artifacts unchanged** (manifests, preregistration, calibration/CLIP artifacts, run configs/history/status/validation predictions, 12 checkpoints, notebooks 01–06, README, Stage 9.7.1–13A.1 docs/reports); the phone test set was read only through the guarded pipeline and not modified. The authorization status constant `PHONE_TEST_ACCESS_STATUS` was updated to `authorized_stage13b_2026-12-21` to reflect the explicit user authorization (status metadata only; no statistical effect).
