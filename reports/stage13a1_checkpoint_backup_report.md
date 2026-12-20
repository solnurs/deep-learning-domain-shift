# Stage 13A.1 Report — Documentation Correction & Checkpoint Backup

**Date:** 2026-12-21
**Protocol ID:** `final_experiment_freeze_v1.0_2026-12-21`
**Branch / HEAD:** `main` / `ce1e1fda8498f72ddce20a230e6a18b81cb55576`
**Scope:** (A) correct the checkpoint-loading documentation; (B) create and verify a local backup of all 12 E0/E1 checkpoints and prepare (not publish) a GitHub Release. **No phone-test access; no phone evaluation; no Git write operations.**

| Component | Status |
|---|---|
| Documentation correction (`docs/model_artifacts.md`) | **PASS** |
| Best checkpoint loading verification (6/6) | **PASS** |
| Last checkpoint loading verification (6/6) | **PASS** |
| Local backup archive structure | **PASS** |
| Checkpoint SHA-256 verification (12/12) | **PASS** |
| Archive integrity verification | **PASS** |
| Backup independence (off-device / external copy) | **FAIL — not independent (same physical disk)** |
| GitHub Release preparation | **PASS WITH CONDITIONS** (prepared; NOT published; `gh` unavailable → auth/permissions NOT VERIFIED) |
| Test suites | **PASS** (127/127, 70/70, 318/318) |
| Frozen artifact integrity | **PASS** (96/98 baseline OK; only the two intended docs changed) |
| Phone-test access | **NOT AUTHORIZED — not accessed** |
| **Overall** | **PASS WITH CONDITIONS — NO-GO for phone evaluation until an off-device backup exists and the user explicitly authorizes the evaluation** |

---

## 1. Executive summary

- The incorrect Stage 9.8 statement that all 12 checkpoints load with `weights_only=True` has been corrected in `docs/model_artifacts.md`, together with the full security rationale and the caveat that a matching SHA-256 only confirms identity to a specific trusted frozen artifact.
- `src/evaluation/model_loader.py` was inspected and already implements the required conditions (approved path, size, SHA-256 before loading, trusted `weights_only=False` only for `last_checkpoint.pt`, strict `weights_only=True` and no fallback for `best_model.pt`, no integrity bypass). No loader code change was needed.
- A local backup of all 12 checkpoints was created **outside the repository** at `../../checkpoint_backup_stage13a1/` with `README.md`, `SHA256SUMS`, `manifest.json`, the per-run `checkpoints/` tree and the archive `checkpoint_backup_stage13a1.tar.gz`.
- **Archive:** 511,748,294 bytes; SHA-256 `86fd2672e794676daae79e5d7e85243f5c786c9ff8e61ebd476b050e93833808`. Verification by independent extraction: 15 files (12 checkpoints + README + SHA256SUMS + manifest), 12/12 sizes and SHA-256 match the frozen protocol, `shasum -a 256 -c SHA256SUMS` → 12 OK, manifest consistent, no dataset/private files, original checkpoints unchanged.
- The backup is on the **same physical disk** as the originals (sibling folder) → it is a local second copy, **not** an independent off-device backup. A GitHub Release is prepared (`RELEASE_NOTES.md`, exact command) but **not published** (`gh` CLI not installed; auth/permissions NOT VERIFIED).
- All test suites pass (127/127, 70/70, 318/318). No phone-test access occurred.

---

## 2. Initial repository state

- Branch `main`, HEAD `ce1e1fda8498f72ddce20a230e6a18b81cb55576`, `main...origin/main [ahead 2]`, staged files 0.
- Modified: `README.md` (Stage 9.7.1), `docs/DEVELOPMENT_LOG.md` (Stage 13A append). Untracked: `docs/dataset_provenance_errata.md`, `docs/evaluation_pipeline.md`, `docs/final_experiment_protocol.md`, `docs/model_artifacts.md`, `notebooks/06_Validation_Results_and_Analysis.ipynb`, `reports/`, `results/` (dry-run only), `src/evaluation/`, `tests/test_evaluation_pipeline.py`. All Stage 9.7.1–13A changes preserved.
- `predictions/` and `weights/` empty; `results/final_phone_evaluation/` absent; `results/dry_run_validation/` untouched.
- All 12 checkpoint files present under `experiments/runs/<run_id>/` with sizes matching `protocol.FROZEN_RUNS`.
- Backup environment: `gh` CLI **not installed**; `/Volumes` contains only `Macintosh HD`; `~/Library/CloudStorage` empty; iCloud Drive folder exists (`~/Library/Mobile Documents/com~apple~CloudDocs`); free disk ≈ 34 GiB.

---

## 3. Documentation correction — **PASS**

`docs/model_artifacts.md` updated:
- Removed the inaccurate sentence “Each `best_model.pt` and `last_checkpoint.pt` was loaded with `torch.load(..., weights_only=True)` — succeeded for all 12 files”.
- Replaced with the corrected statement: `best_model.pt` 6/6 load with `weights_only=True`; `last_checkpoint.pt` 6/6 contain NumPy objects (optimizer/scheduler/RNG/history state) rejected by the weights-only unpickler and are loaded with `weights_only=False` only after approved-path + size + SHA-256 verification against frozen hashes; the loader records `load_mode`.
- Added §8 with the 7-point security rationale: (1) approved frozen run path only; (2) file size check; (3) SHA-256 checked before loading; (4) trusted `weights_only=False` only after successful verification; (5) unknown checkpoint files rejected; (6) no pickle fallback for arbitrary files; (7) integrity checks cannot be disabled.
- Explicit caveat added: `weights_only=False` can execute code during pickle deserialisation; a matching SHA-256 does **not** make an arbitrary checkpoint safe — it only confirms that the file is byte-identical to one specific trusted artifact whose hash was recorded in advance. The six last checkpoints are trusted local artifacts from the approved Colab training runs.
- Added the backup path, archive SHA-256, `SHA256SUMS`, verification results, limitations and Release status.

**Code–documentation consistency:** `src/evaluation/model_loader.py` (`verify_checkpoint_file` before `_load_checkpoint_payload`, fallback allowed only for `checkpoint_kind == "last"`, `best` strict `weights_only=True`, metadata + strict state-dict checks, no disable switch) matches all conditions. **No loader code change was required.**

---

## 4. Best checkpoint loading verification — **PASS**

| Run | SHA-256 (prefix) | Size (bytes) | Epoch | Load mode |
|---|---|---:|---:|---|
| `scratchcnn_seed0` | `9e57d91bb1ae` | 1,579,893 | 5 | `weights_only=True` |
| `scratchcnn_seed1` | `38acdb5476bb` | 1,579,893 | 5 | `weights_only=True` |
| `scratchcnn_seed2` | `9eab11c22c34` | 1,579,893 | 5 | `weights_only=True` |
| `resnet18_seed0` | `bcee607893aa` | 44,808,075 | 5 | `weights_only=True` |
| `resnet18_seed1` | `3cf4974a6878` | 44,808,075 | 4 | `weights_only=True` |
| `resnet18_seed2` | `589722f376a2` | 44,808,075 | 4 | `weights_only=True` |

6/6 loaded with `weights_only=True`; not modified.

---

## 5. Last checkpoint loading verification — **PASS**

| Run | SHA-256 (prefix) | Size (bytes) | Completed epoch | Load mode |
|---|---|---:|---:|---|
| `scratchcnn_seed0` | `ca7a8dab90bf` | 4,745,810 | 5 | trusted SHA-256-verified `weights_only=False` |
| `scratchcnn_seed1` | `d3b974ae487f` | 4,745,874 | 5 | trusted SHA-256-verified `weights_only=False` |
| `scratchcnn_seed2` | `51eaf208e610` | 4,745,874 | 5 | trusted SHA-256-verified `weights_only=False` |
| `resnet18_seed0` | `8e4d9b7bb64b` | 134,339,413 | 5 | trusted SHA-256-verified `weights_only=False` |
| `resnet18_seed1` | `e2b6d51a97f0` | 134,339,477 | 5 | trusted SHA-256-verified `weights_only=False` |
| `resnet18_seed2` | `3d01aabceb99` | 134,339,477 | 5 | trusted SHA-256-verified `weights_only=False` |

6/6 verified (size + SHA-256 before deserialisation; metadata `model`, `seed`, `config_hash`, `dataset_version`, `completed_epoch`, `total_epochs`; strict state-dict load); not modified.

---

## 6. Backup archive structure — **PASS**

Location (outside the repository, sibling directory): **`../../checkpoint_backup_stage13a1/`**

```text
checkpoint_backup_stage13a1/
├── checkpoint_backup/
│   ├── README.md
│   ├── SHA256SUMS                  # 12 entries (checkpoints/<run>/<file>)
│   ├── manifest.json               # 12 checkpoint entries + protocol metadata
│   └── checkpoints/
│       ├── scratchcnn_seed0/{best_model.pt, last_checkpoint.pt}
│       ├── scratchcnn_seed1/{best_model.pt, last_checkpoint.pt}
│       ├── scratchcnn_seed2/{best_model.pt, last_checkpoint.pt}
│       ├── resnet18_seed0/{best_model.pt, last_checkpoint.pt}
│       ├── resnet18_seed1/{best_model.pt, last_checkpoint.pt}
│       └── resnet18_seed2/{best_model.pt, last_checkpoint.pt}
├── checkpoint_backup_stage13a1.tar.gz
├── checkpoint_backup_stage13a1.tar.gz.sha256
├── verification_report.json
├── RELEASE_NOTES.md                # prepared release description (not published)
└── SHA256SUMS                      # copy of the 12-entry checksums for release asset use
```

- **Archive:** `checkpoint_backup_stage13a1.tar.gz`, **511,748,294 bytes** (≈ 511.75 MB / 488.0 MiB), **SHA-256 `86fd2672e794676daae79e5d7e85243f5c786c9ff8e61ebd476b050e93833808`**.
- **Total checkpoint payload:** 556,419,829 bytes (12 files).
- **Archive contents:** exactly 15 files — 12 checkpoint files + `checkpoint_backup/README.md` + `checkpoint_backup/SHA256SUMS` + `checkpoint_backup/manifest.json`. No macOS AppleDouble `._*` entries (the first `bsdtar` archive contained AppleDouble metadata and was discarded; the archive was rebuilt with Python `tarfile` using only the 15 real files).
- **Manifest fields (per checkpoint):** `run_id`, `model_id`, `seed`, `checkpoint_type`, `original_path`, `backup_path`, `file_name`, `size_bytes`, `sha256`, `config_hash`, `dataset_version`, `best_epoch`, `epoch_recorded`, `completed_epoch`/`total_epochs` (last), `n_parameters`, `preprocessing_id`, `load_mode`, `weights_identical_to_best`; plus `protocol_id`, `dataset_version`, `source_repository_head`, `created_at_utc`, `n_checkpoints`, `total_size_bytes`.
- **Excluded:** no `data/`, no raw/validation/phone images, no credentials/API keys, no `.env`, no temporary files, no Python environments.

---

## 7. Checkpoint SHA-256 verification — **PASS**

All 12 frozen hashes match (original files, backup directory copies, and extracted archive files):

| Run | Type | SHA-256 |
|---|---|---|
| `scratchcnn_seed0` | best | `9e57d91bb1ae8e2378ab5dda056d1b5a44bb7a113bdb5c762160f5e6f615437b` |
| `scratchcnn_seed0` | last | `ca7a8dab90bf46b3cc6a1b80427c8c4891e875a62247707907860b5f8341546f` |
| `scratchcnn_seed1` | best | `38acdb5476bbd072d11b617c7b67e484937d5d2c5099c7116c3cf4a25b9071a9` |
| `scratchcnn_seed1` | last | `d3b974ae487fae8550870dc32939732c72121332e4e283fba8affbe3b533a0fb` |
| `scratchcnn_seed2` | best | `9eab11c22c34ac9d63c563180eb10568cb6f5713928b23d1aa514afb86be3f48` |
| `scratchcnn_seed2` | last | `51eaf208e610165aa3321dce7b5a1b71e6ba38139b524198a7c4537c80f23d84` |
| `resnet18_seed0` | best | `bcee607893aa925dfa4efcba1e416368dd54d2b0ee936a7d582e3a907263a4d5` |
| `resnet18_seed0` | last | `8e4d9b7bb64b9479570d632bc6ed7634e1bf1fbceeea9b08c68d7c7430dba38b` |
| `resnet18_seed1` | best | `3cf4974a6878b594b54565e07fa068d2ada0bf5b184edb5c7a16cbf676c1f480` |
| `resnet18_seed1` | last | `e2b6d51a97f0c9c7a4dc9c4d9afa619314b2ee6172ce04831933762b80d4a0fd` |
| `resnet18_seed2` | best | `589722f376a263d6908e868f88647a0f05d7c09f240d6ff73a92f3c2f2f8a623` |
| `resnet18_seed2` | last | `3d01aabceb9936252a276f5946fd9c156cbea5390eac34835561dd9b89d195f4` |

Original checkpoints unchanged after backup/verification (12/12 hashes equal frozen values).

---

## 8. Archive integrity verification — **PASS**

Independent verification: archive extracted to a fresh temporary directory (not overwriting originals), checks then temporary directory removed.

| Check | Result |
|---|---|
| Archive exists and is non-empty | PASS (511,748,294 bytes) |
| Archive SHA-256 equals `.sha256` file | PASS |
| Archive opens and extracts (`tarfile`) | PASS |
| Files inside archive | 15 = 12 checkpoints + README.md + SHA256SUMS + manifest.json |
| Exactly 12 checkpoint files, expected runs and kinds | PASS |
| Extracted checkpoint sizes match frozen protocol | 12/12 |
| Extracted checkpoint SHA-256 match frozen protocol | 12/12 |
| `shasum -a 256 -c SHA256SUMS` inside extracted `checkpoint_backup/` | exit 0; 12 OK / 0 failed |
| Manifest consistent with frozen protocol and originals | PASS (12 entries) |
| Extracted README/SHA256SUMS/manifest identical to backup dir copies | PASS |
| No dataset/images/private/credential files; no `._*` entries; no absolute/`..` paths | PASS |
| Original checkpoints unchanged | PASS |

Full machine-readable result: `../../checkpoint_backup_stage13a1/verification_report.json` (`all_checks_pass: true`).

---

## 9. Backup independence assessment — **FAIL (not independent off-device backup)**

- The backup directory/archive is a sibling of the repository in `~/Documents/final-project/` on the **same physical disk** (`/System/Volumes/Data` on `Macintosh HD`). It protects against accidental deletion/corruption inside the repository working tree, but **not** against disk or device failure. It is a **local second copy, not an independent backup**.
- `/Volumes` contains only `Macintosh HD` (no external drive). `~/Library/CloudStorage` is empty.
- The iCloud Drive folder `~/Library/Mobile Documents/com~apple~CloudDocs` exists and is writable; copying the archive there would upload it to an external cloud service and was **not** done without explicit user approval.
- **Consequence:** the Stage 13A backup blocker is only partially mitigated. An off-device backup (GitHub Release publication or another independent medium/cloud location approved by the user) is still required before the final phone-test evaluation.

---

## 10. GitHub Release preparation — **PASS WITH CONDITIONS (prepared; NOT published)**

- **Proposed title:** `DSSC5113 Final Project — Frozen E0/E1 Checkpoints`
- **Proposed tag:** `final-experiment-checkpoints-v1.0`
- **Release notes file:** `../../checkpoint_backup_stage13a1/RELEASE_NOTES.md` (protocol ID `final_experiment_freeze_v1.0_2026-12-21`; dataset version `train-693c32d1_val-4582ace7`; E0/E1 models; six runs; best vs last description; full SHA-256 table; verification instructions; statement of frozen artifacts; explicit exclusion of phone-test images, raw dataset and credentials).
- **Proposed assets:**
  - `checkpoint_backup_stage13a1.tar.gz` — 511,748,294 bytes, SHA-256 `86fd2672e794676daae79e5d7e85243f5c786c9ff8e61ebd476b050e93833808`
  - `checkpoint_backup_stage13a1.tar.gz.sha256` — 101 bytes
  - `SHA256SUMS` — 12 checkpoint checksums (1,326 bytes)
- **Exact publication command (prepared, NOT executed):**

```bash
gh release create final-experiment-checkpoints-v1.0 \
  checkpoint_backup_stage13a1.tar.gz \
  checkpoint_backup_stage13a1.tar.gz.sha256 \
  SHA256SUMS \
  --repo solnurs/deep-learning-domain-shift \
  --title "DSSC5113 Final Project — Frozen E0/E1 Checkpoints" \
  --notes-file RELEASE_NOTES.md
```

- **CLI/authentication status:** `gh` is **not installed** (`gh not found`). Therefore GitHub authentication status, repository release permissions and the existence of prior Releases are **NOT VERIFIED**. No publication was attempted. `github_release_published = false`.

---

## 11. Test results — **PASS**

| Suite | Result |
|---|---|
| `python3 tests/test_evaluation_pipeline.py` | **127/127 PASS** |
| `python3 tests/test_training_pipeline.py` | **70/70 PASS** |
| `python3 tests/test_calibration.py` | **318/318 PASS** |

No tests access the phone test set; no phone inference/metrics were run.

---

## 12. Git status

```text
## main...origin/main [ahead 2]
 M README.md                                          (Stage 9.7.1, unchanged)
 M docs/DEVELOPMENT_LOG.md                            (Stage 13A + Stage 13A.1 append-only)
?? docs/dataset_provenance_errata.md                  (Stage 9.7.1)
?? docs/evaluation_pipeline.md                        (Stage 12/13A)
?? docs/final_experiment_protocol.md                  (Stage 11/13A)
?? docs/model_artifacts.md                            (Stage 9.8; corrected in Stage 13A.1)
?? notebooks/06_Validation_Results_and_Analysis.ipynb (Stage 10)
?? reports/                                           (Stage 10 + Stage 13A + new Stage 13A.1 report)
?? results/                                           (dry_run_validation only; untouched)
?? src/evaluation/                                    (Stage 12/13A)
?? tests/test_evaluation_pipeline.py                  (Stage 12/13A)
```

`git diff --stat`: `README.md` (+6/−5), `docs/DEVELOPMENT_LOG.md` (+45). `git diff --name-only`: `README.md`, `docs/DEVELOPMENT_LOG.md`. Staged: 0. HEAD unchanged (`ce1e1fda8498f72ddce20a230e6a18b81cb55576`). No Git write operations performed. The backup directory is outside the repository and does not appear in `git status`.

---

## 13. Remaining blockers

1. **Off-device / independent backup (blocker):** the verified archive is on the same physical disk as the originals. Publication as a GitHub Release (command prepared) or copy to another independent medium/cloud location needs explicit user approval.
2. **Explicit phone-test authorization (gate):** still `not_authorized`; the single guarded evaluation cannot run without the user's explicit authorization token/flag.
3. **Git commit/push** of the accumulated Stage 9.7.1–13A.1 changes — requires separate approval.
4. **Dry-run artifact storage decision** (`results/dry_run_validation/` untracked).
5. **E2 phone evaluation:** not approved (not a blocker for confirmatory H1–H4).
6. *(Minor)* `docs/DEVELOPMENT_LOG.md` still has no separate backfill entries for Stage 9.7–12 (documented in their own docs/reports); optional.

---

## 14. Final verdict

**Stage 13A.1: PASS WITH CONDITIONS.**
- Documentation correction: **PASS**; loader implementation matches the documented security conditions.
- Best/last checkpoint loading verification: **PASS** (6/6 `weights_only=True`; 6/6 trusted SHA-256-verified fallback).
- Local backup archive: created, verified, structure and hashes **PASS**; archive SHA-256 `86fd2672e794676daae79e5d7e85243f5c786c9ff8e61ebd476b050e93833808`, size 511,748,294 bytes.
- Backup independence: **FAIL** (same-disk local copy only); GitHub Release **prepared, NOT published** (`gh` unavailable → auth/permissions NOT VERIFIED).
- Tests: **PASS** (127/127, 70/70, 318/318).
- **Phone evaluation remains NO-GO** until an off-device backup exists and the user explicitly authorizes the single guarded evaluation.

**Phone-test safety confirmation (Stage 13A.1):**

```text
phone_test_accessed = false
phone_images_decoded = 0
phone_inference_runs = 0
phone_metrics_computed = false
phone_predictions_created = false
phone_final_evaluation_executed = false
github_release_published = false
```

Evidence: no command in Stage 13A.1 listed, opened, hashed, decoded or evaluated anything under `data/test_phone/`; `git status --porcelain -- data` is empty; backup creation/verification touched only the 12 checkpoint files and backup metadata outside the repository; phone-mode CLI was never invoked; no GitHub CLI/API call was made.
