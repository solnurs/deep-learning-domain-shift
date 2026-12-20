# Can You Trust Your Model Outside the Lab?

DSSC5113 Final Project — Option A (individual work).

**Research question:** "How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?"

**Scope (final):** two models — **E0 Scratch CNN** and **E1 Fine-tuned ResNet-18** — each trained with random seeds 0, 1, 2. Primary metric: macro-F1. CLIP zero-shot is not part of this project.

**Status:** phone test set validated, frozen and pushed to the public GitHub repository (commit `8a4e26329ac746583fa85641ecec1643b6148b10`, tag `test-set-lock`; see [Test-set lock](#test-set-lock)). Training data: **1,146 clean images accepted** (all 10 classes ≥ 100). **Stage 3 complete:** group-aware train/validation split (917 train / 229 validation, seed 42, all integrity checks pass) and preprocessing/augmentation defined — see [Train/validation split and preprocessing](#trainvalidation-split-and-preprocessing-stage-3). Model training has not started.

---

## Repository layout

```text
deep-learning-domain-shift/
├── README.md
├── requirements.txt
├── src/config.py                 # environment detection, paths, class mapping, seeds, device selection
├── src/data.py                   # manifest checks, group-aware split, integrity checks, transforms
├── notebooks/
│   ├── 01_Data_Collection_and_EDA.ipynb      # Part A: phone test set validation
│   ├── 02_Preprocessing_and_Splitting.ipynb  # group-aware train/val split + preprocessing
│   └── ... (00, 03–08 added as the workflow reaches each stage)
├── data/
│   ├── test_phone/               # frozen test set: sanitized JPEGs + manifest.csv + SHA256SUMS
│   ├── manifests/                # source audits, final manifest, train.csv, val.csv, split_info.json
│   └── raw/                      # training images, gitignored
├── experiments/                  # experiment_log.csv, run configs/histories (added later)
├── predictions/                  # saved validation/test predictions (added later)
├── results/                      # tables, figures, failure gallery (added later)
├── weights/                      # trained checkpoints or links + SHA-256 (added later)
├── report/report.pdf             # 1–2 page report (added at the end)
└── slides/slides.pdf             # at most 5 slides (added at the end)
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

The same mapping is used in every manifest, model output, prediction file, confusion matrix, report and slide.

---

## Phone test set (`data/test_phone/`)

- **200 photographs**, 10 classes × 20 photos. Each class has 5 physical specimens (`<class>_s1` … `<class>_s5`); each specimen is photographed under all four lighting conditions.
- **Conditions:** 4 lighting levels (daylight, dim, flash, lamp), 4 backgrounds (black, wood, white, tabletop), 4 camera angles (45deg, side, close, top), 5 photos per class per condition.
- **Design note:** background and angle are coupled by design: `black` ↔ `45deg`, `white` ↔ `close`, `wood` ↔ `side`, `tabletop` ↔ `top`. Background and angle effects therefore cannot be separated in error analysis.
- **Capture:** iPhone 15 Pro Max; EXIF capture dates 2026-12-17 to 2026-12-19.
- **Originals vs committed copies:** the original HEIC files (3024×4032, with camera metadata) are kept privately and are **not** in the repository. Committed evaluation copies are sanitized 1200×1600 JPEG (quality 92, RGB) with **all EXIF/GPS removed**. Original-file hashes are recorded in the manifest so each committed image can be traced to its original.
- **Manifest:** `data/test_phone/manifest.csv` with columns: `image_id, filename, class_name, class_id, specimen_id, lighting, background, camera_angle, collection_date, original_file_hash, original_filename, capture_datetime, sanitized_sha256, width, height`.
- **Integrity:** `data/test_phone/SHA256SUMS` lists SHA-256 for every committed image and the manifest. Verify from `data/test_phone/` with `shasum -a 256 -c SHA256SUMS` (macOS) or `sha256sum -c SHA256SUMS`.
- **Freeze rule:** after the dedicated test-set commit, no image may be added, removed, relabeled or edited. The test set is evaluated **once**, after all model, temperature and threshold choices are frozen on validation data. Original photos with metadata are shown at the defense.

### Validation status (notebook 01)

- 200/200 images present and readable; 10 classes × 20; 5 specimens per class; 50 per lighting/background/angle.
- 0 exact duplicates, 0 true near-duplicates (pHash check; closest pairs are different objects with similar composition).
- 0/200 committed JPEGs contain EXIF metadata (GPS stripped).
- `SHA256SUMS` verified for all 200 images and the manifest.
- Label review: all 200 thumbnails inspected; labels consistent with the rules below; borderline cases documented below.

### Test-set lock

- **Freeze commit (test set only):** `8a4e26329ac746583fa85641ecec1643b6148b10`
- **Git tag:** `test-set-lock`
- **Locked on:** 2026-12-20
- **Manifest SHA-256:** `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`
- **Rule:** do not add, remove, relabel or edit any file in `data/test_phone/` after this commit. Any later change invalidates reported test results. Verify with `shasum -a 256 -c SHA256SUMS` inside `data/test_phone/`.

---

## Labeling rules (with labeled examples)

General rule: each photograph contains one physical specimen; the class label belongs to the specimen and is kept for all photos of that specimen. Backgrounds or containers are ignored. Images containing more than one distinct class, or a specimen not belonging to any of the 10 classes, are excluded.

| class | Rule | Labeled example |
|---|---|---|
| apple | Any apple variety, red/green/yellow | `apple/apple_s1_daylight.jpg` |
| banana | Banana fruit, yellow/green/red, single or bunch | `banana/banana_s1_daylight.jpg` |
| bell_pepper | Sweet pepper (*Capsicum annuum*), blocky or elongated, any color. Chili/hot peppers excluded. | `bell_pepper/bell_pepper_s1_daylight.jpg` |
| carrot | Carrot root, whole or trimmed, orange/yellow varieties | `carrot/carrot_s1_daylight.jpg` |
| cucumber | Cucumber fruit, slicing or pickling types; zucchini excluded | `cucumber/cucumber_s1_daylight.jpg` |
| lemon | Lemon fruit, yellow to orange-yellow, including Meyer lemon; lime excluded | `lemon/lemon_s1_daylight.jpg` |
| onion | Bulb onion, red/yellow/white; green onions/scallions and garlic excluded | `onion/onion_s1_daylight.jpg` |
| orange | Sweet orange fruit, round to slightly oval, orange to yellow-orange; mandarin, tangerine and grapefruit excluded | `orange/orange_s1_daylight.jpg` |
| potato | Potato tuber, red/white/yellow; sweet potato excluded | `potato/potato_s1_daylight.jpg` |
| tomato | Tomato fruit, any variety or shape including cherry/plum; processed tomato products excluded | `tomato/tomato_s1_daylight.jpg` |

**Ambiguous cases and decisions (fixed before the freeze):**

- **Elongated sweet peppers:** `bell_pepper_s3_lamp` and `bell_pepper_s3_daylight` are elongated red sweet peppers, not blocky bell peppers. They remain in `bell_pepper` because the class is defined as sweet peppers (*Capsicum annuum*), not only blocky shapes; chili/hot peppers are excluded.
- **Yellow/orange citrus:** colour alone does not separate lemon from orange. `lemon_s2_flash` is an orange-yellow lemon (Meyer-type) and stays `lemon`; `orange_s4_dim` is a yellow-orange orange and stays `orange` — both follow the identity of the physical specimen recorded at collection. Labels are never changed after the freeze.
- **Ripeness / colour variation:** green bananas, red onions and yellow tomatoes keep their class labels; ripeness is not a separate class.
- **Multiple objects / occlusion:** only single-specimen photos are included in the test set; any photo with a second class in frame is excluded.

### Training images: labeling and quality-control rules

The same 10 class definitions and class IDs apply to all training images. In addition:

- **Valid training image:** a photograph of raw, whole, unprocessed produce of the target class; the target object is clearly visible and identifiable; multiples of the same class are allowed; the image is not an illustration, drawing, cartoon, logo, packaging-only shot, screenshot, or processed/cooked/sliced dish; no second class is prominently visible. Images with ambiguous species/colour identity are rejected rather than guessed.
- **Mixed-class images:** rejected. This includes market stalls, fruit bowls and mixed crates with several classes, even when the target class is present. An example removed after audit was an Open Images photo boxed as both `bell_pepper` and `tomato` ("Ratatouille ingredients").
- **Ambiguous cases in training:** clementines, tangerines, mandarins, pomelos and grapefruits are rejected from `orange`; limes from `lemon`; chili/habanero/paprika peppers from `bell_pepper`; zucchini/courgette/squash from `cucumber`; shallots/scallions/garlic from `onion`; cooked, pickled, peeled or sliced produce is rejected for all classes. Unripe/green specimens (green tomatoes, green bananas) remain in their botanical class when clearly identifiable.
- **Open Images crop validation:** a candidate is kept only if the annotation box is non-depiction, non-group, not truncated/occluded, has width/height at least 5% of the image (screening pool used ≥10% and area ≥3%), and the bounding box coordinates are valid (`0 ≤ xmin < xmax ≤ 1`, `0 ≤ ymin < ymax ≤ 1`). The crop is cut from the downloaded full-resolution image with a 4% box margin (clamped to image bounds), without upscaling; **minimum final crop size is 224×224 px**. Crops that are smaller, invalid, or fail the second visual check are rejected. Crop coordinates and size are recorded in the final manifest.
- **Wikimedia Commons validation:** originals are downloaded and decoded at full resolution; actual pixel dimensions, format and readability are verified; every accepted image is checked again to confirm that the downloaded file matches the intended class. Candidate titles are also audited for class conflicts (e.g., "lime", "clementine", "chili", "zucchini", "shallot", "cooked", "salad").
- **Second visual QC:** every downloaded image/crop is reviewed again after download; rejects are preserved with reasons in `data/manifests/step2_rejected_audit.csv`.
- **Duplicates and grouping:** exact SHA-256 duplicates keep one canonical representative; near-duplicates (64-bit pHash Hamming distance ≤8) share a group ID and are never split across train/validation; pairs at distance 9–14 are reviewed manually and kept unless they are confirmed related, in which case they share a group ID. Images are grouped only when genuinely related (same original image, same box, near-duplicate cluster, same specimen/session); images are **not** grouped by author automatically.
- **Test-set leakage:** every downloaded image/crop is compared with the frozen 200-image phone test set by SHA-256 and pHash; any exact or ≤8-bit match is removed from training and recorded with the matching test `image_id`. Test files are read-only and never modified.

---

## Training data — final status (Step 2 + Step 1c/2b top-up)

- **Source manifests:** `data/manifests/step1_candidate_shortlist.csv` (1,111 screened candidates) + Step 1c/2b top-up (217 screened candidates) → `data/manifests/step2_final_manifest.csv` (**1,146 final accepted images** with attribution, crop coordinates, hashes and group IDs) and `data/manifests/step2_rejected_audit.csv` (**182 rejection records**).
- **Downloads:** 1,325 of 1,328 candidate originals obtained (Step 2: 654/657 Open Images, 454/454 Commons; Step 1c: 68/68 Open Images, 149/149 Commons); 3 Open Images candidates failed all size variants and were not replaced. Open Images originals were fetched at the best available Flickr size (`k` 2048 preferentially; logged per image). Commons originals were obtained at original width via `commons.wikimedia.org/w/thumb.php` after the upload host returned HTTP 429; every download is logged in `step2_download_log_*.csv` and `step2b_download_log_*.csv`.
- **Full-resolution QC:** Step 2: 78 Open Images crops rejected for being <224×224 (no upscaling), 3 download failures, and 72 candidates rejected at the second visual QC; Step 1c: 7 crops <224×224, 6 title-conflict shallots, 1 exact duplicate, and 15 second-QC rejections; 182 total rejections.
- **Final accepted counts (after Step 1c/2b):** apple 102, banana 102, bell_pepper 106, carrot 152, cucumber 112, lemon 100, onion 135, orange 109, potato 121, tomato 107 — **total 1,146** (Open Images 585, Commons 561).
- **Classes below 100:** none. The limited Step 1c/2b top-up added 188 accepted images (banana +17, bell_pepper +9, carrot +68, lemon +4, onion +40, orange +40, tomato +10) and rejected 29 (7 crop too small, 6 title-conflict shallots, 1 exact duplicate, 15 second-QC). No further expansion is planned.
- **Duplicates / groups:** 1 exact SHA-256 duplicate removed (`commons_5f63c49d00fa` → canonical `commons_a18b1e03d6a0`); near-duplicate/series groups G001–G009 share group IDs (G002 is a singleton after its partner was rejected in second QC; G008/G009 are new carrot pairs from Step 1c). All 60 pHash 9–14 pairs were reviewed; besides G006/G007 no other related pairs were confirmed.
- **Leakage:** 0 exact hash matches and 0 pHash matches ≤8 against the frozen test set (including the 203 new Step 1c candidates; minimum distance 11 for Step 2 and 13 for Step 1c; same-class 9–14-bit comparisons visually inspected and clearly different). No test file was modified.
- **Raw data:** originals and OI crops are stored in `data/raw/` (gitignored, 1.1 GB total: 299 MB Open Images, 769 MB Commons, 104 MB crops).

---

## Train/validation split and preprocessing (Stage 3)

Notebook: `notebooks/02_Preprocessing_and_Splitting.ipynb`; helpers: `src/data.py`; outputs: `data/manifests/train.csv` (917 rows), `data/manifests/val.csv` (229 rows), `data/manifests/split_info.json`.

- **Method:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on the 1,146-image training pool, classification target `class_name`, groups `group_id` (near-duplicate/series groups stay in one split). One fold was chosen as validation by a pre-declared rule: eligible folds must contain all 10 classes, be within ±2 pp of 20%, pass a class-count chi-square check (α = 0.05) and have ≥15 validation images per class; among eligible folds the one with the smallest maximum per-class source-share deviation (pp) from the full pool is selected. **Fold 0 selected:** 917 train / 229 validation (80.02% / 19.98%).
- **Class distribution (train / validation):** apple 83/19, banana 77/25, bell_pepper 87/19, carrot 125/27, cucumber 92/20, lemon 80/20, onion 113/22, orange 85/24, potato 89/32, tomato 86/21.
- **Source distribution (Open Images / Wikimedia Commons):** train 467/450, validation 118/111. Per-class source mix: bell_pepper 63.2% vs 52.8% Open Images (validation vs full pool, +10.3 pp), carrot 59.3% vs 62.5%, cucumber 25.0% vs 22.3%, orange 75.0% vs 77.1%, potato 6.2% vs 11.6%; apple, banana and tomato are Open Images only; lemon and onion are Commons only (documented source–class confounding).
- **Integrity (all PASS, 29 checks):** 1,146 unique candidate IDs, zero train/validation overlap, zero `group_id` overlap and every multi-image group kept in one split; all view paths exist and decode; zero exact SHA-256 duplicates across splits; **zero cross-split pHash pairs ≤8** (closest cross-split pair at distance 10; 6 pairs at 10–12 re-inspected visually — cross-class collisions or clearly different photos); no test `image_id`, path, SHA-256 or pHash ≤8 overlap with the frozen phone test set (minimum pHash distance 11); `data/test_phone/SHA256SUMS` verifies 201/201 and the test set is unchanged.
- **pHash note:** integrity checks use pHash recomputed from the current view files (`phash_recomputed` in `train.csv` / `val.csv`); `phash_view` in `step2_final_manifest.csv` is missing for 188 Step 1c images and differs by 1–2 bits for 24 stored values (same images). The source manifest is unchanged.
- **Deterministic preprocessing (both models):** aspect-preserving **letterbox** — resize longer side to 224 px (LANCZOS), centre-pad to 224×224 with 0 (no crop, no distortion) → `ToTensor()` → ImageNet normalisation, mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`. Validation/test transform has no randomness.
- **Training augmentation (train only, conservative, not tuned):** `RandomHorizontalFlip(p=0.5)`, `RandomRotation(±15°, bilinear, fill 0)`, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)`.
- **Reproduce:** from the repository root run `python3 -m nbconvert --to notebook --execute --inplace notebooks/02_Preprocessing_and_Splitting.ipynb`; a clean-kernel run regenerates identical `train.csv`, `val.csv` and `split_info.json` (execution takes about one minute because all 1,146 view images are hashed).
- **Limitations:** per-class validation counts 19–32; source–class confounding persists; grouping covers pHash ≤8 near-duplicates and manually confirmed series only; Open Images views are bbox crops while Commons views are full originals.

---

## Notebooks and environments

The same canonical notebook files are used locally and on Google Colab (and Kaggle as backup); there are no environment-specific copies.

- `src/config.py` detects the environment (`colab` / `kaggle` / `local`), resolves `PROJECT_ROOT` and `DATA_ROOT` centrally, holds the class mapping and seeds, and selects the device (`cuda` → `mps` → `cpu`).
- Local Jupyter (Apple M4, 16 GB RAM, MPS; no CUDA) is used for development, data inspection, EDA, preprocessing and evaluation.
- Google Colab GPU is used for model training; Kaggle GPU is the backup. The training notebooks print the actual GPU model/memory and library versions at the start of every session and write them to the experiment log.
- On Colab, the repository is cloned/pulled into `/content/deep-learning-domain-shift`; raw training data may live on Drive or `/content/data`, while the test set always comes from the repository. Notebook 00 will contain the environment/Colab bootstrap cell.
- Notebook 01 (Part A) validates the frozen phone test set. Notebook 02 creates the group-aware train/validation split, runs the integrity checks and defines preprocessing/augmentation (`src/data.py`).

**Planned notebook order:** `00_Project_Setup` → `01_Data_Collection_and_EDA` → `02_Preprocessing_and_Splitting` → `03_Scratch_CNN` → `04_ResNet18_FineTuning` → `05_Statistical_Evaluation` (contains the single guarded FINAL TEST EVALUATION cell) → `06_Calibration_and_Selective_Prediction` → `07_Error_Analysis` → `08_Final_Results` (includes the one-cell inference demo).

---

## Environment used for data preparation and Stage 3

- macOS 26.6.2, Apple M4, 16 GB RAM, MPS available, CUDA unavailable.
- Python 3.12.9, torch 2.14.0, torchvision 0.29.0, pillow 13.0.0, pillow-heif 1.9.0, numpy 2.2.6, pandas 2.3.3, scipy 1.16.3, scikit-learn 1.7.2.
- Pinned requirements: see `requirements.txt`.

## Data sources and licenses

Training data (1,146 images) comes from **Open Images V7** (585 images, 8 boxable classes, all CC BY 2.0, cropped from the original images) and **Wikimedia Commons** (561 images, all 10 classes: CC BY-SA 361, CC BY 101, CC0 66, public domain 33); no Fruits-360 or other sources were used. Per-image source, author, licence, licence URL, attribution string, source page URL and original URL are recorded in `data/manifests/step2_final_manifest.csv` and preserved in `train.csv` / `val.csv`; raw training images are not redistributed in the repository (`data/raw/` is gitignored). Attribution strings must be preserved when results are reported; Open Images crops (CC BY 2.0) indicate modification, and Commons CC BY-SA images are only resized on the fly for model input.
