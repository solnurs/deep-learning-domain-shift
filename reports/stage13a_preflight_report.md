# Stage 13A Preflight Report — Final Protocol Approval & Phone Evaluation Preflight

**Date:** 2026-12-21
**Protocol ID:** `final_experiment_freeze_v1.0_2026-12-21`
**Branch / HEAD:** `main` / `ce1e1fda8498f72ddce20a230e6a18b81cb55576` (`Add reproducible environment configurations`)
**Scope:** protocol approval record, seed-policy verification, last-epoch / specimen-cluster sensitivity readiness, checkpoint integrity, backup assessment, pipeline guards and tests. **No phone-test evaluation was performed.**

| Component | Status |
|---|---|
| Approved seed policy documentation | **PASS** |
| Seed-policy implementation verification | **PASS** (no change needed in bootstrap logic) |
| Last-epoch sensitivity readiness | **PASS** (after fixing last-checkpoint loading; validation check PASS) |
| Specimen-cluster sensitivity readiness | **PASS** (synthetic verification only) |
| Checkpoint integrity (12 files) | **PASS** |
| Independent checkpoint backup | **FAIL — blocker** (no independent backup found; Release not published) |
| Evaluation pipeline guards / readiness | **PASS** |
| Test suites | **PASS** (127/127, 70/70, 318/318) |
| Frozen artifact integrity | **PASS** (see §11) |
| Phone-test access | **NOT AUTHORIZED — not accessed** |
| **Overall readiness for Stage 13B (phone evaluation)** | **READY WITH CONDITIONS — NO-GO until checkpoint backup and explicit user authorization** |

---

## 1. Executive summary

- The user approved the preregistered seed policy **A + C1 `seed_averaged_metrics`** (per-seed reporting + mean ± SD; seed-averaged primary estimand using unweighted means of per-seed metrics; identical paired bootstrap indices; no probability ensemble) and the secondary analyses **last-epoch sensitivity** and **specimen-cluster sensitivity**. This is recorded in `docs/final_experiment_protocol.md` (§0, §6) and `src/evaluation/protocol.py`.
- E2 phone evaluation remains **not approved**; phone-test access remains **not authorized**.
- Seed-policy implementation was inspected and matches the approved policy; no statistical logic change was required.
- **Discrepancy found and fixed (code):** `last_checkpoint.pt` payloads contain NumPy objects (optimizer/RNG/history state), so `torch.load(weights_only=True)` fails for them. This contradicted the Stage 9.8/11–12 statement that all 12 checkpoints loaded with `weights_only=True`. `model_loader` now uses `weights_only=True` for all six `best_model.pt` files and, for `last_checkpoint.pt` only, falls back to `weights_only=False` **after** SHA-256/size verification, recording `load_mode`. A synthetic test covers the fallback and the rejection of the fallback for `best` checkpoints.
- Last-epoch sensitivity assembly was added to the pipeline (`last_epoch_validation_runs`, `last_epoch_sensitivity_analysis`); on web validation the six `last_checkpoint.pt` models reproduce `history.csv` epoch-5 Macro-F1 exactly (max |diff| 1.1e-16); last-epoch state_dicts are identical to best for `scratchcnn_seed0/1/2` and `resnet18_seed0`, and differ for `resnet18_seed1/2`.
- Specimen-cluster bootstrap was verified on synthetic 10-class × 5-specimen × 4-photo data: clusters stay whole, classes are never mixed, resampling is deterministic.
- No independent local backup of the project checkpoints was found. This is the only technical blocker before the final evaluation; in addition, the phone-test evaluation still requires explicit user authorization.
- **`phone_test_accessed = false`** — no phone-test directory listing, file read, hash, decode, inference or metric was performed.

---

## 2. Initial repository state

- **Branch:** `main`; **HEAD:** `ce1e1fda8498f72ddce20a230e6a18b81cb55576`; tracking `main...origin/main [ahead 2]`; staged files: 0.
- **Working tree:** `M README.md` (Stage 9.7.1); untracked `docs/dataset_provenance_errata.md`, `docs/model_artifacts.md`, `docs/final_experiment_protocol.md`, `docs/evaluation_pipeline.md`, `notebooks/06_Validation_Results_and_Analysis.ipynb`, `reports/`, `results/` (dry-run only), `src/evaluation/`, `tests/test_evaluation_pipeline.py`. All previous Stage 9.7.1–12 changes preserved.
- **Directories:** `predictions/` empty; `weights/` empty; `results/dry_run_validation/` contains the 6 dry-run prediction CSVs + `run_metadata.json`, `validation_metrics.json`, `dry_run_verification.json`; `results/final_phone_evaluation/` absent.
- **Checkpoints:** 12 files (6 `best_model.pt`, 6 `last_checkpoint.pt`) present under `experiments/runs/<run_id>/`.
- **Discrepancies with the Stage 11+12 report / earlier documentation:**
  1. **`weights_only=True` claim for all 12 checkpoints was inaccurate.** Actual: `best_model.pt` 6/6 load with `weights_only=True`; `last_checkpoint.pt` 6/6 contain NumPy arrays (`train_generator_state`, `history_rows`, dtype objects) and require `weights_only=False` (done only after SHA-256 verification). Code fixed in `src/evaluation/model_loader.py`; `docs/model_artifacts.md` (Stage 9.8) still contains the inaccurate sentence and was **not** edited automatically (correction proposed; see §13).
  2. `docs/DEVELOPMENT_LOG.md` previously ended with the Stage 9.5/9.6 entry; entries for Stage 9.7–12 were not separately appended there (their records live in `docs/dataset_provenance_errata.md`, `docs/model_artifacts.md`, `reports/validation_results_summary.md`, `docs/final_experiment_protocol.md`, `docs/evaluation_pipeline.md`). Stage 13A appends its own entry; historical entries are unchanged.
  3. Everything else matched the Stage 11+12 report (Git state, dry-run outputs, `predictions/`/`weights/` empty).

---

## 3. Approved seed policy — **PASS**

Recorded in `docs/final_experiment_protocol.md` §0/§6 and `src/evaluation/protocol.py`:

```text
SEED_POLICY_STATUS = approved
SEED_POLICY        = seed_averaged_metrics
```

- Uses all six seed-matched best checkpoints (E0 seeds 0/1/2, E1 seeds 0/1/2); no single-seed selection.
- Per-seed results are saved separately (`predictions/<run_id>.csv`, `metrics_by_run` per run; bootstrap outputs contain per-seed entries and mean ± SD).
- Primary estimands are unweighted means of the three seed-specific metrics, computed inside each bootstrap replicate with identical resample indices across seeds (and both models for H2/H4).
- No probability/confidence averaging or ensemble exists in the code.
- `Protocol.SEED_POLICY_STATUS = "approved"` (previously `proposed_awaiting_user_approval`); the legacy alias `SEED_POLICY_PROPOSED` now equals `seed_averaged_metrics`.
- The pipeline still requires an explicit `--seed-policy seed_averaged_metrics` in phone mode (operational guard; no silent default).
- This approval confirms preregistration §9.2/§10.4; no preregistration text was modified.

**Implementation verification (Step 3): PASS — no changes to bootstrap math were needed.**
- All three seeds are included for both models (`RUN_IDS`, `model_runs`).
- H1/H2/H4 compute per-seed metrics on the same resample, then unweighted-mean across seeds (`np.mean(np.stack([...]), axis=0)`); `H2` pairs E1 and E0 with the same indices; no probability averaging anywhere.
- H1 uses independent validation/phone index matrices; H2/H3b/H4 use one paired index matrix; `B = 10,000`, `seed = 2026`, percentile `[2.5, 97.5]`, `method="linear"`.
- H4 boundary convention (`SA = 0` when `|A| = 0`) and degeneracy rule (`B0 ≥ 1%` for any seed or observed coverage 0) are unchanged and tested.
- `evaluate_phone_predictions` and bootstrap functions do not read the phone test set; inputs are arrays/frames passed by the caller.

---

## 4. Primary statistical estimand — **PASS**

- **H1 (domain shift, per model m):** `D̄_m = (1/3) Σ_s [MacroF1_val(m,s) − MacroF1_phone(m,s)]`, independent bootstrap (validation 229 and phone 200 resampled independently; same matrices across seeds and models); supported if `D̄_m > 0` and lower CI > 0.
- **H2 (E1 vs E0):** `Δ̄ = (1/3) Σ_s [MacroF1_phone(E1,s) − MacroF1_phone(E0,s)]`, paired bootstrap over 200 phone photos, identical indices for both models and all seeds; supported if `Δ̄ > 0` and lower CI > 0; seed heterogeneity descriptive only.
- **H3b:** per-run `NLL / ECE15 / Brier / accuracy` after − before with frozen `T*`; paired bootstrap over phone photos; improved / worsened / no detectable change; per seed + mean ± SD.
- **H4 (per model):** `Δ̄_SA,m = (1/3) Σ_s [SA_{m,s}(τ) − FA_{m,s}]`, paired bootstrap with frozen τ, boundary convention and degeneracy rule.
- **Reproducibility parameters:** `B = 10,000`; `numpy.random.default_rng(2026)`; percentile linear; fixed labels 0..9, `zero_division=0`; two independent matrices for H1; no iteration dropped.

---

## 5. Last-epoch sensitivity readiness — **PASS**

- **Approved status:** `LAST_EPOCH_SENSITIVITY = approved` (secondary; never replaces primary H1/H2/H4).
- **Checkpoint loading fix:** `model_loader.load_e0_e1_model(..., checkpoint_kind="last")` verifies SHA-256/size first, then loads with the SHA-256-verified `weights_only=False` fallback (NumPy state in payload) and records `load_mode`; `best` remains strictly `weights_only=True` (fallback rejected by test).
- **All six `last_checkpoint.pt` files verified:** sizes, SHA-256, metadata (`completed_epoch=5`, `total_epochs=5`, config hash, dataset version), strict state_dict load, parameter counts, architecture/head shape.
- **Last-epoch validation check (web validation only, no files written):** every last-epoch Macro-F1 reproduces the epoch-5 row of the frozen `history.csv`:

| Run | Last-epoch val Macro-F1 | `history.csv` epoch 5 | abs diff | Best epoch | state_dict == best? |
|---|---:|---:|---:|---:|---|
| `scratchcnn_seed0` | 0.633821465 | 0.633821465 | 0 | 5 | **yes** |
| `scratchcnn_seed1` | 0.600319298 | 0.600319298 | 0 | 5 | **yes** |
| `scratchcnn_seed2` | 0.647295483 | 0.647295483 | 0 | 5 | **yes** |
| `resnet18_seed0` | 0.944242856 | 0.944242856 | 1.11e-16 | 5 | **yes** |
| `resnet18_seed1` | 0.924205290 | 0.924205290 | 1.11e-16 | 4 | no |
| `resnet18_seed2` | 0.934804827 | 0.934804827 | 0 | 4 | no |

- **Identical-weight handling:** `protocol.LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS` = `True` for `scratchcnn_seed0/1/2` and `resnet18_seed0` (best epoch = last epoch = 5). In phone mode these four runs **reuse the best predictions** for sensitivity (metadata: `weights_identical_to_best = true`, `reused_best_predictions = true`), so no duplicate artificial experiment is created. `resnet18_seed1/2` (best epoch 4 vs last epoch 5) are evaluated separately from `last_checkpoint.pt` and saved as `<run_id>_last.csv`.
- **Implementation:** `last_epoch_validation_runs(...)` (validation-only) and `last_epoch_sensitivity_analysis(...)` (same independent bootstrap as H1) added to `src/evaluation/run_evaluation.py`; `run_phone_final_evaluation(..., include_last_epoch_sensitivity=True)` attaches results under `last_epoch_sensitivity`; synthetic test `test_last_epoch_sensitivity` added (PASS). Not executed on phone data.

---

## 6. Specimen-cluster sensitivity readiness — **PASS (synthetic verification only)**

- **Approved status:** `SPECIMEN_CLUSTER_SENSITIVITY = approved` (secondary; primary remains photo-level bootstrap per preregistration §10.5).
- **Existing implementation verified with synthetic data only** (no phone manifest or phone directory was read):
  - `cluster_expanded_index_matrix` expands clusters to their member image indices; with a synthetic 10 classes × 5 specimens × 4 photos design (50 clusters, 200 photos) the output is `(B, 200)`;
  - every bootstrap row consists of whole 4-photo clusters (no partial clusters);
  - every sampled cluster's photos keep their original class (no artificial cross-class clusters);
  - resampling is deterministic for seed 2026 (repeat identical);
  - unequal-size clusters are rejected with `ValueError` (the frozen phone design is equal-size 50 × 4);
  - H1/H2/H4 accept `cluster_labels` and use the expanded indices for paired comparisons; H1 keeps validation resampling independent.
- **Runtime metadata:** at authorized phone-evaluation time the specimen labels are taken from the `specimen_id` column of the frozen phone manifest (`data/test_phone/manifest.csv`), loaded only after the authorization guard. This column is documented in the README; it was **not** read during Stage 13A. Unresolved precondition: none for the implementation; the real cluster labels can only be verified after authorization.

---

## 7. Checkpoint integrity — **PASS**

All 12 files exist; sizes and SHA-256 match `protocol.FROZEN_RUNS` and `docs/model_artifacts.md`:

| Run | `best_model.pt` SHA-256 (prefix) | Epoch | Size (bytes) | Load mode | `last_checkpoint.pt` SHA-256 (prefix) | Epoch | Size (bytes) | Load mode |
|---|---|---:|---:|---|---|---:|---:|---|
| `scratchcnn_seed0` | `9e57d91bb1ae` | 5 | 1,579,893 | `weights_only=True` | `ca7a8dab90bf` | 5 | 4,745,810 | SHA-verified fallback |
| `scratchcnn_seed1` | `38acdb5476bb` | 5 | 1,579,893 | `weights_only=True` | `d3b974ae487f` | 5 | 4,745,874 | SHA-verified fallback |
| `scratchcnn_seed2` | `9eab11c22c34` | 5 | 1,579,893 | `weights_only=True` | `51eaf208e610` | 5 | 4,745,874 | SHA-verified fallback |
| `resnet18_seed0` | `bcee607893aa` | 5 | 44,808,075 | `weights_only=True` | `8e4d9b7bb64b` | 5 | 134,339,413 | SHA-verified fallback |
| `resnet18_seed1` | `3cf4974a6878` | 4 | 44,808,075 | `weights_only=True` | `e2b6d51a97f0` | 5 | 134,339,477 | SHA-verified fallback |
| `resnet18_seed2` | `589722f376a2` | 4 | 44,808,075 | `weights_only=True` | `3d01aabceb99` | 5 | 134,339,477 | SHA-verified fallback |

- Metadata (model, seed, config hash, dataset version, epoch/completed epoch), strict `load_state_dict`, parameter counts (391,466 / 11,181,642), and head shapes verified for all 12.
- Model-state equality: best = last for 4 runs; best ≠ last for `resnet18_seed1/2` (expected).
- Checkpoint files were not modified; no retraining; no packages installed/downloaded.

---

## 8. Backup status — **FAIL (blocker)**

- `weights/` is empty; no `.pt`/`.pth` file is tracked in Git (`git ls-files '*.pt' '*.pth'` → 0); `experiments/runs/**/*.pt` and `weights/**` are gitignored.
- Searched for an independent local backup (no phone data touched): `~/Desktop`, `~/Downloads`, `/Volumes`, `~/Library/CloudStorage`, and checkpoint-pattern files (`*.pt`, `*.pth`, `*best_model*`, `*weights*.zip/tar*`, `SHA256SUMS`, `*domain-shift*`) in `~/Documents` outside the repository. **No copy of the six `best_model.pt` / six `last_checkpoint.pt` files was found.** `~/Documents/dssc5113-final/` contains differently named checkpoints from a different project layout (`finetune_resnet18_s0.pt`, `scratch_cnn_s0.pt`, `ladder_*`), not a backup of the frozen artifacts, and was not used.
- **Consequence:** the only copies of the 12 checkpoints are in this working directory. Loss of the machine would make the guarded phone evaluation impossible. This is a real blocker for the final evaluation.
- **Recommended backup strategy (not executed; requires approval):** publish a GitHub Release (e.g. tag `v1.0-weights`) containing at least the six `best_model.pt` files, ideally also the six `last_checkpoint.pt` files (needed for the last-epoch sensitivity of `resnet18_seed1/2`; the other four last state_dicts equal best), plus `SHA256SUMS` generated from the hashes in the table/`docs/model_artifacts.md`, a release note referencing `final_experiment_freeze_v1.0_2026-12-21` and `docs/model_artifacts.md`, and a verification command. No raw web data and no phone-test images should be included. Update README with the release link and SHA-256.

---

## 9. Evaluation pipeline verification — **PASS**

- **Guard readiness (synthetic paths only; no phone mode executed):** tested by `tests/test_evaluation_pipeline.py`:
  - missing phone authorization flag → `GuardError`;
  - missing/short `DSSC_PHONE_EVAL_AUTHORIZATION` token → `GuardError`;
  - missing/invalid seed policy → `GuardError`;
  - invalid dataset mode → `GuardError`;
  - invalid output directories (inside phone path, `predictions/` for dry-run, dry-run dir for phone mode, non-empty directory overwrite) → `GuardError` / `EvaluationDataError`;
  - invalid checkpoint hash/size/architecture/class count/metadata → `ModelVerificationError`.
- **Output guards:** validation dry-run defaults to `results/dry_run_validation/`; phone mode defaults to `predictions/` + `results/final_phone_evaluation/`; non-empty outputs refused.
- **Preprocessing:** frozen `letterbox224_imagenet_v1`; other preprocessing IDs rejected.
- **Schema / metrics / bootstrap:** unchanged from Stage 12; `evaluate_phone_predictions` uses approved seed-averaged metric aggregation, frozen `T*`/τ, pre-registered bootstrap parameters and conventions.
- The existing dry-run outputs (pre-approval metadata string) were **not rerun or overwritten**.

---

## 10. Test results — **PASS**

| Suite | Result |
|---|---|
| `python3 tests/test_evaluation_pipeline.py` | **127/127 PASS** |
| `python3 tests/test_training_pipeline.py` | **70/70 PASS** |
| `python3 tests/test_calibration.py` | **318/318 PASS** |

New checks added in Stage 13A: last-checkpoint SHA-verified trusted fallback (and refusal of fallback for `best`), last-epoch sensitivity synthetic assembly, phone-like cluster design (10 classes × 5 specimens × 4 photos; whole clusters, class preservation, determinism), approved statuses (seed policy approved, secondary approved, E2/phone access not approved, last-vs-best identity map). All evaluation tests use synthetic fixtures only; none touches `data/test_phone/`.

---

## 11. Frozen artifact integrity — **PASS**

- SHA-256 baseline of 98 protected files recorded before Stage 11/12 (all `data/manifests/*`, preregistration + CLIP protocol/amendment, calibration artifacts, CLIP artifacts, run configs/history/status/predictions/checkpoints, experiment log, archive, README, notebooks 01–06, `src/*.py`, existing tests, Stage 9.7.1/9.8/10 reports and figures) — re-verified in Stage 13A: **97/98 byte-identical; the only changed file is `docs/DEVELOPMENT_LOG.md` (append-only; old 57,548 bytes SHA-256 `0e2613201b56ce45b0c7eed8ee03a85e8088f5c4c26386a8dfde054d377a5307` preserved as an exact byte prefix).**
- Unchanged in Stage 13A: all dataset manifests (15/15), `docs/hypothesis_preregistration.md`, `docs/clip_exploratory_protocol.md`, `docs/preregistration_amendment_clip_2026-12-21.md`, all 7 Stage 7 calibration artifacts, all 5 E2 artifacts, all E0/E1 configs/history/status/val_predictions and 12 checkpoints, notebooks 01–06, `README.md`, `docs/dataset_provenance_errata.md`, `docs/model_artifacts.md`, `reports/validation_results_summary.md` and figures, `tests/test_training_pipeline.py`, `tests/test_calibration.py`.
- Intentionally modified in Stage 13A: `docs/final_experiment_protocol.md`, `docs/evaluation_pipeline.md`, `docs/DEVELOPMENT_LOG.md` (append-only; old content prefix preserved byte-for-byte), `src/evaluation/protocol.py`, `src/evaluation/guards.py`, `src/evaluation/model_loader.py`, `src/evaluation/run_evaluation.py`, `tests/test_evaluation_pipeline.py`; new `reports/stage13a_preflight_report.md`.

---

## 12. Git status

```text
## main...origin/main [ahead 2]
 M README.md                                     (Stage 9.7.1, unchanged)
?? docs/dataset_provenance_errata.md             (Stage 9.7.1, unchanged)
?? docs/evaluation_pipeline.md                   (Stage 12 doc; updated Stage 13A)
?? docs/final_experiment_protocol.md             (Stage 11 doc; updated Stage 13A)
?? docs/model_artifacts.md                       (Stage 9.8, unchanged)
?? notebooks/06_Validation_Results_and_Analysis.ipynb (Stage 10, unchanged)
?? reports/                                      (Stage 10 + new stage13a_preflight_report.md)
?? results/                                      (dry_run_validation only; unchanged in Stage 13A)
?? src/evaluation/                               (Stage 12 package; updated Stage 13A)
?? tests/test_evaluation_pipeline.py             (Stage 12 tests; updated Stage 13A)
```

- Staged files: **0**. HEAD unchanged (`ce1e1fda8498f72ddce20a230e6a18b81cb55576`); branch `main`, ahead 2.
- No `git add` / `commit` / `push` / `reset` / `checkout` / `clean` / rebase was performed.

---

## 13. Remaining blockers

1. **Checkpoint backup (blocker):** no independent local backup; weights not published. Create a GitHub Release (or other independent backup) with SHA256SUMS before the final evaluation.
2. **Explicit phone-test authorization (gate):** not yet granted. The final evaluation requires the user's explicit authorization token/flag (and remains blocked in the CLI otherwise).
3. **Documentation discrepancy correction pending approval:** `docs/model_artifacts.md` still states that all 12 checkpoints loaded with `weights_only=True`; actual: best 6/6 `weights_only=True`, last 6/6 SHA-verified `weights_only=False` fallback. Not silently edited in Stage 13A.
4. **Git operations pending approval:** the Stage 9.7.1–13A changes are uncommitted/unpushed (ahead 2); commit/push needs separate approval.
5. **Dry-run artifact storage decision:** `results/dry_run_validation/` (9 files) is untracked; decide whether to commit or keep local.
6. **E2 phone evaluation:** not approved; not a blocker for the confirmatory H1–H4 evaluation.
7. *(Minor)* `docs/DEVELOPMENT_LOG.md` has no separate entries for Stage 9.7–12 (documented elsewhere); optional backfill note can be added later.

---

## 14. Final readiness verdict

**READY FOR STAGE 13B (SINGLE GUARDED PHONE-TEST EVALUATION) WITH CONDITIONS — currently NO-GO.**

- Scientific/statistical protocol: approved, frozen and consistent with preregistration §9.2/§10.4; primary estimands, bootstrap settings, boundary/degeneracy conventions verified.
- Pipeline: guards, model loading (best and last checkpoints), preprocessing, prediction schema, metrics, bootstrap and last-epoch / specimen-cluster sensitivity assembly all implemented and tested (127/127 + 70/70 + 318/318).
- Checkpoint integrity: 12/12 verified against frozen hashes.
- **Conditions to lift NO-GO:** (a) create and verify an independent checkpoint backup/Release; (b) obtain explicit user authorization for the single phone-test evaluation; (c) optionally approve the `docs/model_artifacts.md` correction and the Git commit/push.

**Phone-test safety confirmation (Stage 13A):**

```text
phone_test_accessed = false
phone_images_decoded = 0
phone_inference_runs = 0
phone_metrics_computed = false
phone_predictions_created = false
phone_final_evaluation_executed = false
```

Evidence: no command in Stage 13A listed, opened, hashed, decoded or evaluated anything under `data/test_phone/`; `git status --porcelain -- data` is empty; all verification scripts used web validation (`data/manifests/val.csv`, `data/raw/` validation images) or synthetic temporary fixtures; the phone-mode CLI was never invoked with an authorization token, and guard tests operate only on synthetic temporary project roots.
