# Dataset Provenance Errata — Web Training Pool (Stage 9.7.1)

**Date:** 2026-12-21
**Dataset version:** `train-693c32d1_val-4582ace7`
**Status:** documentation-only errata addendum to the Stage 9.7 raw-dataset reproducibility audit (verdict: PARTIAL).
**Related documents:** `README.md` (§ Dataset, § Data sources and licenses, § Reproducibility and data availability), `data/manifests/split_info.json`.

> **Frozen manifests were not modified.** This document changes no dataset file, split, class mapping, experiment configuration or frozen result. All 15 files under `data/manifests/` had identical SHA-256 values before and after the Stage 9.7.1 documentation changes (§9).

---

## 1. Audit scope

- Repository: `deep-learning-domain-shift`, branch `main`, HEAD `ce1e1fda8498f72ddce20a230e6a18b81cb55576` (`Add reproducible environment configurations`); working tree clean at audit time.
- Read-only inputs reviewed: `data/manifests/step2_final_manifest.csv` (1,146 rows × 25 columns), `data/manifests/train.csv` (917 × 30), `data/manifests/val.csv` (229 × 30), `data/manifests/split_info.json`, the four download logs (`step2_download_log_*.csv`, `step2b_download_log_*.csv`), `step2_summary.json`, `step2_rejected_audit.csv`, `step1_screening_summary.json`, the source audits (`source_audit_openimages.csv`, 4,636 rows; `source_audit_commons.csv`, 7,184 rows), and the local `data/raw/` file inventory.
- **Not accessed:** `data/test_phone/` (frozen phone test set; excluded from this audit).
- No download, re-download, split regeneration, training, inference or file modification was performed during the audit. All counts below were re-verified directly from the listed files; where a figure comes from the Stage 9.7 audit and was not re-checked, it is marked "[Stage 9.7]".
- Method: row counts and cross-tabulations; SHA-256 checks; joins by `candidate_id` (Open Images: `candidate_id = 'oi_' + image_id`), by normalised Commons title / `description_url` / `source_page_url`, and set comparisons between the accepted manifest and the download logs.

---

## 2. Confirmed dataset integrity

These properties were confirmed and are **not** affected by the errata below:

- **Composition:** 1,146 accepted web images — Open Images V7 585 + Wikimedia Commons 561; 10 classes; split 917 train / 229 validation; sources in train 467 Open Images / 450 Commons, in validation 118 / 111.
- **Frozen manifest hashes (unchanged):**
  - `data/manifests/step2_final_manifest.csv` — `925a51646c2db184050cf08495029e43138098b0b780079aba55e14cb1c29c10`
  - `data/manifests/train.csv` — `693c32d1b4f2571b2b9f891156fa26039aa02db153757eb96a23baf0535f156f`
  - `data/manifests/val.csv` — `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f`
  - `data/manifests/split_info.json` — `74885f39a9d95f00e1f506d8847b3c549465ebe80adf8f8b3cbb87751e9743dc`
- **File integrity:** all 1,146 view files and all 1,146 local originals exist; SHA-256 equals the manifest for 1,146/1,146 view files and 1,146/1,146 local originals; 0 PIL decode errors; 1,138 JPEG + 8 PNG (all PNG are Commons originals).
- **Open Images crop geometry:** 585/585 crops valid and inside the local originals; manifest dimensions equal local dimensions for 532/532 Step 2 downloads (the 53 Step 1c records have empty manifest dimensions; their dimensions are in the download log).
- **Commons dimensions:** match the download log for 561/561 and the source audit for 548/548 matched records.
- **Duplicates and groups:** 0 duplicate view SHA-256; 0 duplicate original SHA-256; **0 cross-split pHash pairs ≤ 8** (minimum cross-split distance 10; 27 pairs at 9–14, reviewed); within-split pairs ≤ 8: 5 pairs in train and 1 pair in validation, all inside named groups (G001, G003, G004, G005, G008, G009); group overlap train/validation = 0; 1,138 groups (8 multi-image groups). One exact duplicate was rejected during collection (`commons_5f63c49d00fa` → canonical `commons_a18b1e03d6a0` accepted).
- **Split coverage:** `train.csv` + `val.csv` cover exactly the 1,146 final-manifest records; all non-numeric fields agree; numeric fields are semantically equal (differences are float formatting only, e.g. `2048` vs `2048.0`); `phash_recomputed` matches a fresh pHash computation for 1,146/1,146.
- **Download logs:** 1,328 unique `candidate_id`s = 1,146 accepted + 182 rejected; 1,325 `OK` / 3 `FAILED` (Open Images orange, all variants); final-manifest SHA-256 values equal the download-log values for 1,146/1,146.
- **Split checks:** `split_info.json` reports 29/29 checks passed (`all_passed = true`).

---

## 3. Open Images URL variant clarification

The source audit and candidate shortlist store the Flickr `_o` (original-size) URL, but the files actually downloaded for the accepted Open Images records are not uniformly `_o`:

| Acquisition step | Accepted Open Images records | URL variant actually used |
|---|---:|---|
| Step 2 (`step2_download_log_openimages.csv`) | 532 | Flickr `_k` (large; 502 logged as variant `k`, 30 as `cached` with a `_k` URL) |
| Step 1c (`step2b_download_log_openimages.csv`) | 53 | Flickr `_o` (original-size; all 53 have an `_o` URL in `url_used`) |
| **Total** | **585** | 532 `_k` + 53 `_o` |

- The Step 2 Open Images log has 657 rows: 619 variant `k` + 35 `cached` + 3 failed; 532 of these rows are accepted records.
- **Size:** among the 532 `_k` downloads, **481/532 (90.4%) are smaller than the Open Images `original_size_bytes`** recorded in `source_audit_openimages.csv`; median downloaded size 0.44 MB vs median original size 1.54 MB; maximum long side 2,048 px (download log and manifest `original_width`/`original_height`).
- **Implication:** the sentence "crops from full-resolution originals" in earlier README text was inaccurate for 532/585 Open Images files; it has been corrected. The downloaded `_k` files are still ≥ 275×275 px crops and are adequate for the frozen 224×224 model input, so this is a documentation/provenance issue, not a model-input defect.

---

## 4. Commons provenance limitations

- **Composition (accepted records):** 561 = 426 Step 2 + 135 Step 1c (cross-checked against the download logs).
- **Step 2 (426):** `original_url_used` is recorded (`upload.wikimedia.org` URL); the Step 2 Commons log has 454 rows (449 `original_via_thumb_php`, 5 `cached`), 426 accepted.
- **Step 1c (135):** `step2b_download_log_wikimedia_commons.csv` has 149 rows, all `variant = cached`, and **`url_used` is empty for all 149 rows (135 accepted)**. `original_url_used`, `original_width`, `original_height` and `phash_view` are empty in the final manifest for these 135 records. Width, height and SHA-256 are present in the Step 1c log (135/135); `sha256_original`, `original_format`, `title` and `source_page_url` are present in the manifest.
- **Consequence:** the 135 Commons Step 1c images have **no direct original download URL** in any repository manifest or log; they can only be re-obtained manually from the recorded Commons source page and verified against the recorded SHA-256 and dimensions.
- **Source-audit coverage:** 548/561 accepted Commons records match `source_audit_commons.csv` (by normalised title / `description_url`). **13 accepted Commons Step 1c records are absent from `source_audit_commons.csv`** (9 bell_pepper, 4 lemon; 12 train, 1 validation):

| candidate_id | class | split | Commons title |
|---|---|---|---|
| `commons_732b8fff0d70` | lemon | val | File:Lemon Fruit in a Basket.jpg |
| `commons_b070b1a7b425` | lemon | train | File:Lemon fruit in Citrus family.jpg |
| `commons_025721282739` | lemon | train | File:Yes it is lemon, labels can't lie 01.jpg |
| `commons_c715905f52a3` | lemon | train | File:Yes it is lemon, labels can't lie 02.jpg |
| `commons_1219a467df48` | bell_pepper | train | File:Capsicum annuum fruits IMGP0049.jpg |
| `commons_303e64b92452` | bell_pepper | train | File:Capsicum annuum fruits IMGP0044.jpg |
| `commons_9cc01b8c2c3d` | bell_pepper | train | File:Green pepper.jpg |
| `commons_9e1507026e4c` | bell_pepper | train | File:Ají dulce peppers at the flea market of Maracaibo.jpg |
| `commons_8f540465c1f1` | bell_pepper | train | File:Red peppers texture clue169.jpg |
| `commons_02876184ab6d` | bell_pepper | train | File:Capsicum annnuum (365954614).jpg |
| `commons_2c8e196fa308` | bell_pepper | train | File:Liat Portal for Foodie Disorder - Red and Orange Sweet Peppers.jpg |
| `commons_47e573629323` | bell_pepper | train | File:Liat Portal for Foodie Disorder - Mini Sweet Peppers.jpg |
| `commons_eb74118aab01` | bell_pepper | train | File:Green pepper 2026.jpg |

- `source_audit_commons.csv` contains no Commons revision id (`revid`) and no retrieval timestamp field; the acquisition date of each record therefore cannot be proven from the repository alone.

---

## 5. Missing metadata summary

Counts verified directly in `step2_final_manifest.csv` (and split across `train.csv` / `val.csv`):

| Field | Empty / missing | Breakdown |
|---|---:|---|
| `original_url_used` | 188 | all Step 1c: 53 Open Images + 135 Commons; train 146 / val 42. 53 Open Images values are recoverable from `step2b_download_log_openimages.csv`; 135 Commons have no direct URL anywhere. |
| `original_width`, `original_height` | 188 | same 188 Step 1c records; values exist in the Step 1c download logs for all 188 (53 Open Images + 135 Commons). |
| `phash_view` | 188 (empty string) | same 188 Step 1c records; all duplicate/leakage checks use `phash_recomputed`, exported in `train.csv` / `val.csv` and matching a fresh computation 1,146/1,146. |
| `author` | 6 | all Commons, all train: 4 CC BY-SA + 2 Public domain. Their `attribution` string begins with the literal `nan` (format `nan / <license> / <source_page_url>`). In the source audit the corresponding `artist` field is also empty [Stage 9.7]. |
| `license_url` | 46 | all Commons: Public domain 33, CC0 4, CC BY-SA 4.0 3, CC BY-SA 3.0 3, CC BY 2.0 2, CC BY 4.0 1 (train 42 / val 4). 9 of these are attribution-required (3 CC BY + 6 CC BY-SA). |
| `crop_x0`, `crop_y0`, `crop_x1`, `crop_y1` | 561 | all Commons records — expected, because only Open Images records are crops (585/585 Open Images have crop coordinates). |

The six records with an empty `author` field:

| candidate_id | class | license | Commons title |
|---|---|---|---|
| `commons_819175140a75` | lemon | CC BY-SA 2.5 | File:Lemon Long.jpg |
| `commons_e484b2b0e19c` | onion | CC BY-SA 3.0 | File:Oignon.JPG |
| `commons_a9677a9d59e2` | onion | CC BY-SA 3.0 | File:Scalogno_di_Romagna.jpg |
| `commons_5fc1a6d43413` | onion | CC BY-SA 3.0 | File:Red onion centered.jpg |
| `commons_3449a135cf55` | onion | Public domain | File:Boiler Onions (USDA OPC).jpg |
| `commons_d4b45e693deb` | carrot | Public domain | File:Carrots with stems.jpg |

Additional notes:

- The `attribution` column does not contain the licence URL; the URL is stored separately in `license_url` (where present).
- The 188 Step 1c records are the only ones affected by the `original_*` / `phash_view` gaps; 958/1,146 records have `original_url_used` in the final manifest (532 Open Images Step 2 + 426 Commons Step 2).

---

## 6. Licensing and attribution caveats

**Factual dataset composition (from `step2_final_manifest.csv`):**

- Open Images: 585 records, all CC BY 2.0 (`https://creativecommons.org/licenses/by/2.0/`).
- Wikimedia Commons: 561 records — CC BY-SA 361, CC BY 101, CC0 66, Public domain 33. These totals include the 46 records with empty `license_url` listed in §5.

**Potential compliance concerns (flagged for review; no legal conclusions are drawn here):**

1. **Missing `license_url` for 46 Commons records**, including 9 attribution-required records (3 CC BY, 6 CC BY-SA). The licence name is still present in the `license` column, the source page URL is in `source_page_url`, and the `attribution` string still contains the licence name and source page URL; however, the direct licence URL is not stored for these records.
2. **Missing `author` for 6 Commons records** (4 CC BY-SA, 2 Public domain), where the `attribution` string contains a literal `nan` prefix. For the four CC BY-SA records this means the stored attribution string lacks the author name; the author would need to be read from the Commons source page.
3. **Commons CC BY-SA (361 records)** carries share-alike terms for adaptations; the repository does not redistribute the raw images (`data/raw/` is gitignored) and applies on-the-fly resizing only for model input. Whether any produced artifact counts as an adaptation should be reviewed before redistribution of derived material.
4. **Open Images crops (CC BY 2.0)** are modified images (cropped); the manifest records attribution strings and the modification is documented in the README.

These points are recorded as data-provenance/compliance risks to review before any redistribution of images or derivative works beyond the current research repository; they do not affect the integrity of the frozen split or the validation results.

---

## 7. Loose-only Open Images records (35)

Among the 585 accepted Open Images records, **35 have `eligible_after_automated_filters = False` in `source_audit_openimages.csv` and an empty `target_classes_strict`** — i.e. they were matched only by loose class annotations and accepted after visual QC:

| Class | Records | of which Step 2 | of which Step 1c |
|---|---:|---:|---:|
| bell_pepper | 18 | — | — |
| carrot | 10 | — | — |
| orange | 7 | — | — |
| **Total** | **35** | **18** | **17** |

- Split: 25 train / 10 validation.
- `step2_summary.json` notes mention loose-only `bell_pepper` records, but the accepted `carrot` (10) and `orange` (7) loose-only records are not mentioned in the notes [Stage 9.7]. This is a documentation gap, not a data-integrity defect: all 35 records passed the visual QC stage and are part of the frozen manifest and split.

---

## 8. Reproducibility limitations

1. **Acquisition scripts are not in the repository or its history** (Step 1/2 screening and download scripts) [Stage 9.7]. The manifests and logs are the only acquisition record.
2. **Source-audit metadata gaps:** `source_audit_openimages.csv` has no explicit Open Images version field and no retrieval timestamp; `source_audit_commons.csv` has no `revid`/retrieval timestamp. The label "Open Images V7" appears only in the README and in attribution text [Stage 9.7].
3. **Raw data are not in GitHub** (`data/raw/`, ≈ 1.1 GB, gitignored) and there is no automated download script. Manual re-download is possible from recorded URLs where present, except for the 135 Commons Step 1c records (§4), which require the recorded Commons source page plus SHA-256 verification.
4. **`step2_summary.json` aggregate inconsistencies** (verified):
   - the top-level `rejected_by_reason` dictionary sums to **153**, while `total_rejected = 182`; the remaining 29 are Step 1c rejections recorded separately in `step1c_summary.newly_rejected_by_reason` (7 `CROP_TOO_SMALL`, 6 `TITLE_CONFLICT`, 5 `VISUAL2_MULTI`, 5 `VISUAL2_OTHER`, 2 `VISUAL2_PERSON`, 2 `VISUAL2_PROC`, 1 `EXACT_DUPLICATE`, 1 `VISUAL2_PLANT`);
   - `second_visual_qc_rejected = 72` vs 87 rows with `rejection_stage = second_visual_QC` in `step2_rejected_audit.csv` (the difference of 15 is the Step 1c visual rejections);
   - `EXACT_DUPLICATE` (1) and `TITLE_CONFLICT` (6) appear only in `step1c_summary`, not in the top-level `rejected_by_reason`;
   - `accepted_below_100` lists the seven classes that were below 100 images **before** the Step 1c/2b top-up (after the top-up `below_100_classes` is empty).
5. **Rejected files in local `data/raw/`:** 231 files are not referenced by the final manifest; all 231 correspond to rejected candidate IDs (0 orphan files). 179 of the 182 rejected records have files on disk; the 3 `DOWNLOAD_FAILED` records have none [Stage 9.7 counts; unreferenced-file count re-verified].
6. **`split_info.json`** does not store software versions or SHA-256 of its output files; these are documented in the README, the requirements files and the run configuration files.
7. **pHash:** `phash_view` is empty for the 188 Step 1c records; all grouping/leakage checks use `phash_recomputed`.
8. **Open Images files are `_k` for 532/585 records** (≤ 2,048 px, §3), not original-size `_o`.

---

## 9. Frozen manifests were not modified

The SHA-256 values of all 15 files under `data/manifests/` were computed before the Stage 9.7.1 changes and again afterwards; they are identical. `dataset_version` remains `train-693c32d1_val-4582ace7`, and `git status` shows no changes under `data/manifests/`.

| File | SHA-256 (before = after) |
|---|---|
| `source_audit_commons.csv` | `1526e6e6aeba2db7b556097e34e4781c9130dd55ac1c69a64ed00799b4db1eea` |
| `source_audit_openimages.csv` | `09b7cd7652cad707bca8415352582081339aa9206a97bad5241d328480d860d2` |
| `split_info.json` | `74885f39a9d95f00e1f506d8847b3c549465ebe80adf8f8b3cbb87751e9743dc` |
| `step1_candidate_shortlist.csv` | `cabd177541177c32300b20308a869d109299854c8fcd4da43143d82be5fa9fb4` |
| `step1_screening_rejections.csv` | `35393607fd1c16d71d7204551d0e81d221a94fa855dc63425ed494c245b0c97a` |
| `step1_screening_summary.json` | `213e0ded286f87314d32305f20c9160f8a7760e738452615f6dd8d9e3c3125c1` |
| `step2_download_log_openimages.csv` | `6c033b4a3438a77ebcebbe34fc773c635ba88de5abf9fcaaa0c82d02c20bb3dd` |
| `step2_download_log_wikimedia_commons.csv` | `0ed423475e5355d7ffc00f09062719ba91015c4083d58ee761dadcdf703bf410` |
| `step2_final_manifest.csv` | `925a51646c2db184050cf08495029e43138098b0b780079aba55e14cb1c29c10` |
| `step2_rejected_audit.csv` | `fa60ac8e1409da3da495a8a458f5d4ed73d62128cd09a6927fc6abc0b2c3b46d` |
| `step2_summary.json` | `9cee2eeea8ce829e4e5aa72ed6fdf3a10a97068c724bd70f4e2ec8d5ae5a5fa9` |
| `step2b_download_log_openimages.csv` | `54083d3ec59a78d34e5cb6537619bb34a350c65ea0097d5c009715ab8701ee51` |
| `step2b_download_log_wikimedia_commons.csv` | `1570df8932286f1790b81b0a2c6d640e1204abc2972741aa3875501038d5c53e` |
| `train.csv` | `693c32d1b4f2571b2b9f891156fa26039aa02db153757eb96a23baf0535f156f` |
| `val.csv` | `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f` |

The only changes made in Stage 9.7.1 are this document and wording corrections in `README.md` (§ Dataset, § Reproducibility and data availability, § Data sources and licenses, § Labeling rules).

---

## 10. Recommended follow-ups (not executed; require separate approval)

1. For a future dataset version (never a silent edit of the frozen manifests): recover direct Commons original URLs via the Commons API for the 135 Step 1c records and verify against the recorded SHA-256; fill the 6 missing authors and 46 missing `license_url` values from the source pages; record Commons `revid`/retrieval timestamps and the Open Images V7 retrieval date.
2. Consolidate `step2_summary.json` aggregates (or document the Step 1c split in the file itself) and mention all three loose-only classes in its notes.
3. Archive `data/raw/` privately and add a read-only verifier script that re-checks manifest hashes, file hashes and split integrity without modifying frozen files.
4. Add software versions and output SHA-256 to a future `split_info.json` version.
