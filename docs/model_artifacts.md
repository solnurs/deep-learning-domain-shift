# Model Artifacts — Checkpoint Inventory and Verification (Stage 9.8)

**Date:** 2026-12-21
**Repository state:** branch `main`, HEAD `ce1e1fda8498f72ddce20a230e6a18b81cb55576` (`Add reproducible environment configurations`)
**Scope:** read-only inventory and verification of model checkpoints and pretrained-model references used by E0, E1 and E2. No training, no fine-tuning, no phone-test access, no external upload.

> **Summary:** all six approved E0/E1 `best_model.pt` checkpoints exist locally, load cleanly into the approved architectures (no missing/unexpected keys) and match their run metadata. The E2 CLIP model is a pretrained Hugging Face checkpoint identified by a pinned revision and a verified weight SHA-256. **No model weights are stored in GitHub history**; `weights/` is empty. A verified **local backup archive** exists outside the repository (Stage 13A.1, §8). **Stage 14 FINAL:** the six approved E0/E1 **best checkpoints are published** in the GitHub Release [`final-model-weights`](https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights) together with a manifest, SHA-256 sums and download/loading instructions (§9); last-epoch checkpoints are not published.

---

## 1. Verification environment and method

- Local environment: Python 3.12.9, torch 2.14.0, torchvision 0.29.0 (macOS / Apple Silicon; CPU load, `map_location="cpu"`). The checkpoints were originally saved on Google Colab with Python 3.13.18 / torch 2.14.1+cu130 (recorded in each `config.json`).
- SHA-256 and byte sizes computed directly from the files.
- **Corrected in Stage 13A.1 (2026-12-21).** The six `best_model.pt` files load with `torch.load(..., map_location="cpu", weights_only=True)`. The six `last_checkpoint.pt` files contain additional NumPy objects (optimizer/scheduler/RNG/history state) that the weights-only unpickler rejects; for them only, `weights_only=False` is used **after** the file has been verified as a known frozen artifact (approved run path, byte size, SHA-256). See §8 for the security rationale, verification and the backup.
- Metadata in the checkpoint payloads was compared with `experiments/runs/<run_id>/config.json` and `run_status.json`.
- Loading compatibility: `src.models.build_model(model_name, num_classes=10, pretrained_resnet=False)` was instantiated (no ImageNet download), `load_state_dict(state_dict, strict=True)` returned no missing/unexpected keys, and a synthetic forward pass `torch.zeros(1, 3, 224, 224)` (no real or phone-test image) produced shape `(1, 10)` under `torch.no_grad()`.
- No validation metrics were recomputed from checkpoints in this stage; validation numbers are reproduced from the frozen `val_predictions.csv` files (see Stage 8.2 and `reports/validation_results_summary.md`).

---

## 2. Approved E0/E1 checkpoints — `best_model.pt` (used for all reported results)

| Run ID | Model | Seed | Best epoch | Size (bytes) | SHA-256 |
|---|---|---:|---:|---:|---|
| `scratchcnn_seed0` | ScratchCNN (E0) | 0 | 5 | 1,579,893 | `9e57d91bb1ae8e2378ab5dda056d1b5a44bb7a113bdb5c762160f5e6f615437b` |
| `scratchcnn_seed1` | ScratchCNN (E0) | 1 | 5 | 1,579,893 | `38acdb5476bbd072d11b617c7b67e484937d5d2c5099c7116c3cf4a25b9071a9` |
| `scratchcnn_seed2` | ScratchCNN (E0) | 2 | 5 | 1,579,893 | `9eab11c22c34ac9d63c563180eb10568cb6f5713928b23d1aa514afb86be3f48` |
| `resnet18_seed0` | ResNet-18 (E1) | 0 | 5 | 44,808,075 | `bcee607893aa925dfa4efcba1e416368dd54d2b0ee936a7d582e3a907263a4d5` |
| `resnet18_seed1` | ResNet-18 (E1) | 1 | 4 | 44,808,075 | `3cf4974a6878b594b54565e07fa068d2ada0bf5b184edb5c7a16cbf676c1f480` |
| `resnet18_seed2` | ResNet-18 (E1) | 2 | 4 | 44,808,075 | `589722f376a263d6908e868f88647a0f05d7c09f240d6ff73a92f3c2f2f8a623` |

Repository-relative paths: `experiments/runs/<run_id>/best_model.pt` (all exist; gitignored via `experiments/runs/**/*.pt`).

**Common metadata and configuration (verified for all six):**

- Checkpoint payload: `model`, `seed`, `epoch`, `val_macro_f1`, `val_nll`, `val_accuracy`, `config_hash`, `dataset_version`, `model_state_dict`.
- Metadata matches `run_status.json` and `config.json`: model, seed, best epoch, `val_macro_f1` (|Δ| < 1e-12), `config_hash`, `dataset_version = train-693c32d1_val-4582ace7` — **6/6 PASS**.
- Architecture and class count: E0 ScratchCNN — 4 conv blocks (3 → 32 → 64 → 128 → 256 channels), GAP, Dropout 0.3, `Linear(256 → 10)`; head `classifier.2.weight` shape `[10, 256]`; **391,466** parameters. E1 ResNet-18 — torchvision ResNet-18 with `fc = Linear(512 → 10)`; head `fc.weight` shape `[10, 512]`; **11,181,642** parameters. Both match `src/models.py`.
- Strict load: 0 missing keys, 0 unexpected keys; synthetic forward output shape `(1, 10)` — **6/6 PASS**.
- Config hashes: ScratchCNN `359bd07ba00255f51d685b41ea0c2c8533c9eb2338d790fd136f14d7ad99b177`; ResNet-18 `06750ebadb6c5b6de1291e1faf6a9bfb05364d9091b6c973c729164e9ec2e4c8` (approved 5-epoch configuration, preregistration amendment v1.1).
- Validation metrics stored in the checkpoints (web validation, n = 229): ScratchCNN Macro-F1 0.633821 / 0.600319 / 0.647295; ResNet-18 0.944243 / 0.942194 / 0.939190 (seeds 0–2) — identical to `val_predictions.csv` and `run_status.json`.

---

## 3. `last_checkpoint.pt` (resume/last-epoch state; not used for reported results)

| Run ID | Completed epoch | Size (bytes) | SHA-256 |
|---|---:|---:|---|
| `scratchcnn_seed0` | 5 | 4,745,810 | `ca7a8dab90bf46b3cc6a1b80427c8c4891e875a62247707907860b5f8341546f` |
| `scratchcnn_seed1` | 5 | 4,745,874 | `d3b974ae487fae8550870dc32939732c72121332e4e283fba8affbe3b533a0fb` |
| `scratchcnn_seed2` | 5 | 4,745,874 | `51eaf208e610165aa3321dce7b5a1b71e6ba38139b524198a7c4537c80f23d84` |
| `resnet18_seed0` | 5 | 134,339,413 | `8e4d9b7bb64b9479570d632bc6ed7634e1bf1fbceeea9b08c68d7c7430dba38b` |
| `resnet18_seed1` | 5 | 134,339,477 | `e2b6d51a97f0c9c7a4dc9c4d9afa619314b2ee6172ce04831933762b80d4a0fd` |
| `resnet18_seed2` | 5 | 134,339,477 | `3d01aabceb9936252a276f5946fd9c156cbea5390eac34835561dd9b89d195f4` |

- All six match their `run_status.json` (model, seed, config hash, `completed_epoch = 5`, `best_epoch`) — **6/6 PASS**.
- Payload additionally contains `optimizer_state_dict`, `scheduler_state_dict`, RNG states and `history_rows`. `last_checkpoint.pt` files are ~417 MB in total and are **not** needed for the final evaluation or the inference demo if `best_model.pt` is available.
- The model weights in `best_model.pt` and `last_checkpoint.pt` are identical for the runs whose best epoch equals the last epoch (`scratchcnn_seed0/1/2`, `resnet18_seed0`). For `resnet18_seed1` and `resnet18_seed2` the best checkpoint is epoch 4 while `last_checkpoint.pt` is epoch 5; these differ as expected.

---

## 4. Excluded checkpoint material

- `experiments/runs_archive/scratchcnn_seed0__oldcfg-d23da6c1__20261220T120642Z/` contains `best_model.pt` and `last_checkpoint.pt` from the obsolete 30-epoch configuration (`d23da6c1…`, 1 completed epoch). They are **excluded** from all results, tables, figures, the final evaluation and the inference demo, and are gitignored via `experiments/runs_archive/`.
- `weights/` is currently empty.

---

## 5. E2 — CLIP ViT-B/32 pretrained model reference (no task-specific checkpoint)

| Item | Recorded value |
|---|---|
| Model identifier | `openai/clip-vit-base-patch32` (CLIP ViT-B/32, OpenAI CLIP pretrained weights) |
| Implementation | Hugging Face Transformers 5.27.0 (`CLIPModel` / `CLIPProcessor`) |
| Resolved Hub revision | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Weight file | `pytorch_model.bin`, 605,247,071 bytes |
| Weight SHA-256 | `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` |
| Weight source at evaluation time | local Hugging Face cache at the pinned revision (`weights_source = local_cache`) |
| Auxiliary file SHA-256 | `config.json` `b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770`; `preprocessor_config.json` `910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd`; `tokenizer_config.json` `34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad`; `vocab.json` `5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363`; `merges.txt` `f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85` |
| Frozen prompt template | `a photo of a {class}` — 10 fixed prompts in class_id order 0–9 (e.g. `a photo of a bell pepper`), no ensembling, no tuning |
| Prompt-list SHA-256 | `edff5ead5a1499f6d73e273ade5291e2419624cc073fa315a5133c98a89b7778` |
| Preprocessing | Official CLIP preprocessing: RGB, resize shortest edge 224 (bicubic, `resample=3`), center crop 224×224, rescale 1/255, CLIP mean `(0.48145466, 0.4578275, 0.40821073)` / std `(0.26862954, 0.26130258, 0.27577711)`; tokenizer max length 77 |
| Logit scale | `model.logit_scale` raw `4.605170249938965`; `exp` `100.00000639508755` |

**Verification on 2026-12-21:**

- The local Hugging Face cache snapshot at revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` contains `pytorch_model.bin` as a symlink to blob `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`; the SHA-256 of the blob was recomputed and equals the recorded value.
- The same cache also contains a **different** snapshot (`c237dc49a33fc61debc9276459120b7eac67e7ef`, `model.safetensors`). It is **not** the revision recorded for E2; reproduction must use the pinned revision above.
- CLIP weights are not stored in the repository and no task-specific CLIP checkpoint exists (zero-shot inference only). Any machine with network access can fetch the pinned revision from the Hugging Face Hub; the weight SHA-256 above allows verification.

**E2 prediction/metric artifacts (frozen; not modified in this stage):**

| File | SHA-256 |
|---|---|
| `experiments/clip/config.json` | `03a10b0db5beca9ac497fdbfd378cd1456ff82a18ffb9274835cbe550a0dd7f4` |
| `experiments/clip/val_predictions.csv` | `446825a532860a2d1ab438271a6aa46c879f5603e30ec1000d4b3063d2ee3228` |
| `experiments/clip/metrics.json` | `ef181c076d5b11715866cdfcc02edded749d8cde82138e6d18152e87a62cd30b` |
| `experiments/clip/confusion_matrix.png` | `2fb1cc5260a2e9a0cd40db805efce93ff065977198858dc35580c3e1028662a1` |
| `experiments/clip/run_metadata.json` | `cb2d1049e9e08f23ecbd68ce6d748c5e925be3fc007b3fc0672373d4f2d596e6` |

---

## 6. Packaging decision

| Question | Decision / status |
|---|---|
| Which weights are available? | All six E0/E1 `best_model.pt` files exist locally (≈ 139.2 MB total: 134,424,225 bytes ResNet-18 + 4,739,679 bytes ScratchCNN); E2 pretrained weights are available from the Hugging Face Hub at the pinned revision (also verified in the local cache). |
| Which weights are missing? | None for the six approved runs and E2. `weights/` is empty — no packaged copy has been created yet. |
| What can be used for the final demo/evaluation? | The six `experiments/runs/<run_id>/best_model.pt` files (load with `src/models.py::build_model`, `num_classes=10`, then `load_state_dict`); for E2, `openai/clip-vit-base-patch32` at revision `3d74acf9…`. |
| What should stay outside Git? | All `.pt`/`.pth` files: the six `best_model.pt`, all `last_checkpoint.pt`, and the archived run. They are covered by `.gitignore` (`experiments/runs/**/*.pt`, `weights/**/*.pt`, `experiments/runs_archive/`). Pretrained CLIP weights are never committed. |
| Recommended packaging | A GitHub Release containing the checkpoint archive, a `SHA256SUMS` file generated from the frozen hashes, and release notes pointing to this document; README links to the release. **Stage 13A.1:** local archive + release notes prepared; publication still NOT performed and requires explicit approval (§8). |
| SHA-256 to cite in documentation | The six `best_model.pt` hashes in §2 and the CLIP `pytorch_model.bin` hash `a6308213…` in §5. |

**Status of external actions:** no weights were uploaded or published; no GitHub Release was created; no external service was contacted. Stage 13A.1 prepared a local backup archive and release notes only (no upload/publication).

---

## 7. Limitations and risks

- Checkpoints are not in Git history. The six approved best checkpoints are now published in the GitHub Release `final-model-weights` (§9); a local same-disk backup also exists (§8). A truly independent off-device backup is still not established.
- Loading compatibility was verified on the local environment (Python 3.12.9 / torch 2.14.0, CPU). The checkpoints were saved with torch 2.14.1+cu130 on Colab and loaded without issues on CPU; no CUDA-specific state was required.
- This stage verified loadability and metadata consistency; it did not re-run validation inference from checkpoints (frozen `val_predictions.csv` remain the source of truth, and recomputing metrics was out of scope).
- The E2 evaluation depends on the Hugging Face Hub revision and library versions; the pinned revision, weight SHA-256 and `requirements-clip.txt` are the reproducibility anchors.
- No phone-test image was opened, decoded or used for any check.

---

## 8. Stage 13A.1 — Checkpoint loading correction, security rationale and local backup (2026-12-21)

### 8.1 Corrected checkpoint loading statement

| Checkpoint kind | Files | Load mode | Notes |
|---|---:|---|---|
| `best_model.pt` | 6/6 | `torch.load(..., map_location="cpu", weights_only=True)` | Preferred safe weights-only unpickler; verified in Stage 13A/13A.1. |
| `last_checkpoint.pt` | 6/6 | `torch.load(..., map_location="cpu", weights_only=False)` **only after** size + SHA-256 verification against frozen hashes | Payload additionally contains NumPy objects (optimizer/scheduler states, RNG state, `history_rows`) rejected by the weights-only unpickler. The loader records `load_mode` in the loaded-model metadata. |

This corrects the earlier Stage 9.8 phrasing that all 12 checkpoints loaded with `weights_only=True`.

### 8.2 Security rationale for the `weights_only=False` fallback

The fallback is restricted by `src/evaluation/model_loader.py` (`load_e0_e1_model`):

1. **Approved path only:** the checkpoint path comes from the frozen run entry (`protocol.FROZEN_RUNS[run_id]["checkpoints"][checkpoint_kind]`) for one of the six approved runs and `kind ∈ {best, last}`. Unknown `run_id` / `checkpoint_kind` are rejected.
2. **File size checked:** the file size must equal the frozen `size_bytes`.
3. **SHA-256 checked before loading:** the file SHA-256 must equal the frozen hash recorded when the artifacts were created. Any mismatch aborts **before** any deserialisation.
4. **Trusted mode only after verification:** `weights_only=False` is permitted only for `checkpoint_kind == "last"` and only after steps 1–3 pass. For `best_model.pt`, the code requires `weights_only=True` and does **not** fall back (tested).
5. **Unknown checkpoint files are not accepted:** an arbitrary `.pt` file cannot be passed — it has no frozen identity and would fail path/hash/size checks.
6. **No pickle fallback for arbitrary files:** the trusted fallback is a fixed code path for the frozen last checkpoints only; there is no general `weights_only=False` path.
7. **Integrity checks cannot be disabled:** there is no CLI/config switch to skip SHA-256, size, metadata or strict state-dict checks.

**Caveat (important):** `weights_only=False` uses Python pickle deserialisation, which can in principle execute arbitrary code embedded in a malicious file. **A matching SHA-256 does not make an arbitrary checkpoint "safe"**: it only confirms that the file is byte-identical to one specific artifact whose hash was recorded in advance (the frozen protocol). The six `last_checkpoint.pt` files are trusted local artifacts produced by the approved Colab training runs and covered by those frozen hashes. Loading any other checkpoint with `weights_only=False` is not supported by the pipeline.

### 8.3 Implementation verification

Verified in Stage 13A.1: the loader matches the seven conditions above; `best` 6/6 load with `weights_only=True`; `last` 6/6 load through the SHA-256-verified trusted fallback; synthetic tests reject a hash mismatch, a best-kind NumPy payload and unknown runs. No loader code change was required in Stage 13A.1 (the fix was implemented in Stage 13A and re-verified here).

### 8.4 Local backup archive (prepared and verified)

- **Location (outside the repository, sibling directory):** `../../checkpoint_backup_stage13a1/` relative to this file, i.e. `../checkpoint_backup_stage13a1/` relative to the repository root.
- **Tree:**
  - `checkpoint_backup/` — `README.md`, `SHA256SUMS` (12 entries), `manifest.json`, `checkpoints/<run_id>/{best_model.pt,last_checkpoint.pt}` for the six runs;
  - `checkpoint_backup_stage13a1.tar.gz` — archive of `checkpoint_backup/` (15 files: 12 checkpoints + README.md + SHA256SUMS + manifest.json; no macOS AppleDouble `._*` entries);
  - `checkpoint_backup_stage13a1.tar.gz.sha256`;
  - `verification_report.json`;
  - `RELEASE_NOTES.md` (prepared for the future GitHub Release);
  - `SHA256SUMS` (copy for release-asset convenience).
- **Archive size:** 511,748,294 bytes (≈ 511.75 MB / 488.0 MiB).
- **Archive SHA-256:** `86fd2672e794676daae79e5d7e85243f5c786c9ff8e61ebd476b050e93833808`.
- **Total checkpoint payload:** 556,419,829 bytes (12 files).
- **Manifest:** per checkpoint `run_id`, `model_id`, `seed`, `checkpoint_type`, `original_path`, `backup_path`, `size_bytes`, `sha256`, `config_hash`, `dataset_version`, `best_epoch`, `epoch_recorded`, `completed_epoch`/`total_epochs` (last), `n_parameters`, `preprocessing_id`, `load_mode`, `weights_identical_to_best`; plus `protocol_id`, `dataset_version`, `source_repository_head`, `created_at_utc`.
- **Verification results (independent extraction to a temporary directory):** archive opens; 15 files, exactly 12 checkpoint files and the 3 metadata files; all expected run IDs; SHA-256 and sizes of all 12 extracted checkpoints match the frozen protocol (12/12); `shasum -a 256 -c SHA256SUMS` → 12 OK / 0 failed; manifest entries consistent with the frozen protocol; no image/dataset/private/credential files; original checkpoints unchanged (12/12 hashes equal frozen values). Details: `../../checkpoint_backup_stage13a1/verification_report.json`.
- The backup contains **no raw dataset, no validation/phone images, no credentials/API keys and no environment files**.

### 8.5 Backup independence assessment and limitations

- The backup directory and archive are located on the **same physical disk** (Macintosh HD / Data volume) as the repository, in a sibling folder. This protects against accidental deletion/corruption inside the repository directory, but it is **NOT an independent off-device backup** and does not protect against disk or device failure.
- No external volume is mounted (`/Volumes` contains only `Macintosh HD`); `~/Library/CloudStorage` is empty. The iCloud Drive folder (`~/Library/Mobile Documents/com~apple~CloudDocs`) is present and writable, but copying checkpoints there would upload them to an external cloud service and was **not** done without explicit approval.
- **GitHub Release:** prepared (`RELEASE_NOTES.md`, exact `gh release create` command) but **NOT published**. The GitHub CLI (`gh`) is not installed on this machine, so authentication status, release permissions and the existence of an existing Release are **NOT VERIFIED**. No upload/publication occurred.

### 8.6 GitHub Release preparation (not published)

- **Title:** `DSSC5113 Final Project — Frozen E0/E1 Checkpoints`
- **Tag:** `final-experiment-checkpoints-v1.0`
- **Proposed assets:** `checkpoint_backup_stage13a1.tar.gz` (511,748,294 bytes, SHA-256 `86fd2672…`), `checkpoint_backup_stage13a1.tar.gz.sha256`, `SHA256SUMS` (12 entries).
- Release notes file: `../../checkpoint_backup_stage13a1/RELEASE_NOTES.md` (protocol ID, dataset version, E0/E1, six runs, best/last description, SHA256SUMS table, frozen statement, exclusion of phone/raw data).
- Exact command (do not run without explicit approval):

```bash
gh release create final-experiment-checkpoints-v1.0 \
  checkpoint_backup_stage13a1.tar.gz \
  checkpoint_backup_stage13a1.tar.gz.sha256 \
  SHA256SUMS \
  --repo solnurs/deep-learning-domain-shift \
  --title "DSSC5113 Final Project — Frozen E0/E1 Checkpoints" \
  --notes-file RELEASE_NOTES.md
```

- Publication status: **PREPARED — NOT PUBLISHED**.


---

## 9. Stage 14 FINAL — Published weights release (`final-model-weights`, 2026-12-21)

- **Release URL:** https://github.com/solnurs/deep-learning-domain-shift/releases/tag/final-model-weights
- **Release title:** `Final Model Weights — E0 ScratchCNN & E1 ResNet-18 Best Checkpoints`
- **Tag:** `final-model-weights` (points to the final `main` commit; created via GitHub REST API using the repository's existing authenticated Git credential; no token is stored in the repository or documentation).
- **Publication status:** **PUBLISHED** (see verification record in the repository `docs/DEVELOPMENT_LOG.md` Stage 14 FINAL entry; release asset list and public download checks are recorded there).
- **Assets (9):**
  - six approved best checkpoints, renamed by run ID: `scratchcnn_seed0_best_model.pt`, `scratchcnn_seed1_best_model.pt`, `scratchcnn_seed2_best_model.pt`, `resnet18_seed0_best_model.pt`, `resnet18_seed1_best_model.pt`, `resnet18_seed2_best_model.pt` (sizes and SHA-256 equal the frozen values in §2; download destination `experiments/runs/<run_id>/best_model.pt`);
  - `final_model_weights_manifest.json` (4,449 bytes; SHA-256 `8d20bcfdf8b028a7e734e52ae467beb0204de6ce9c2913e5de3f4cea47084052`) — machine-readable manifest with `run_id`, `model_id`, `seed`, `asset_filename`, `destination_path`, `size_bytes`, `sha256`, `checkpoint_epoch`, `config_hash`, `dataset_version`, `load_mode`; total checkpoint payload 139,163,904 bytes;
  - `SHA256SUMS` (576 bytes; SHA-256 `742c2d64e18b59ecbd45e3e33b011823f0675790760bdfad1dacae1abd6fd747`) — six checkpoint hashes with asset filenames;
  - `WEIGHTS_README.md` (4,272 bytes; SHA-256 `b1c9a20321b42b15223a32340342c0bbabe34d4aaf91ae29e92c594fa0dae19f`) — download commands, hash verification, verified loading example and inference-demo command.
- **Not included in the release / public repo:** raw training images, validation or phone images, last-epoch checkpoints, archived obsolete run, local backup archive, credentials/tokens. Only the six best checkpoints are published; all reported primary results use these checkpoints.
- **Loading:** use `src/evaluation/model_loader.load_e0_e1_model(project_root, "<run_id>", checkpoint_kind="best", device="cpu")`; it verifies size, SHA-256, metadata and strict state-dict compatibility and loads with `weights_only=True`.
- **Inference demo:** `python3 -m src.inference_demo --image demo/synthetic_demo_input.png --run-id resnet18_seed0 --top-k 5` (see Notebook 08). The demo refuses phone-test paths and does not modify checkpoints.
- **Historical note:** §8.6 (release `final-experiment-checkpoints-v1.0` containing the 12-checkpoint backup archive) was the Stage 13A.1 plan and remains **not published**; the actual Stage 14 FINAL publication is the six-best-checkpoint release `final-model-weights` described above. The local same-disk backup archive remains unchanged outside the repository.
