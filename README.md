# Can You Trust Your Model Outside the Lab?

DSSC5113 Final Project — Option A (individual work).

**Research question:** "How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?"

**Scope (final):** two models — **E0 Scratch CNN** and **E1 Fine-tuned ResNet-18** — each trained with random seeds 0, 1, 2. Primary metric: macro-F1. CLIP zero-shot is not part of this project.

**Status:** phone test set validated, frozen and pushed to the public GitHub repository (commit `8a4e26329ac746583fa85641ecec1643b6148b10`, tag `test-set-lock`; see [Test-set lock](#test-set-lock)). Training data acquisition, splitting and model training have not started.

---

## Repository layout

```text
deep-learning-domain-shift/
├── README.md
├── requirements.txt
├── src/config.py                 # environment detection, paths, class mapping, seeds, device selection
├── notebooks/
│   ├── 01_Data_Collection_and_EDA.ipynb   # Part A: phone test set validation (Part B added later)
│   └── ... (00, 02–08 added as the workflow reaches each stage)
├── data/
│   ├── test_phone/               # frozen test set: sanitized JPEGs + manifest.csv + SHA256SUMS
│   ├── manifests/                # train/val/source manifests (added later)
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

---

## Notebooks and environments

The same canonical notebook files are used locally and on Google Colab (and Kaggle as backup); there are no environment-specific copies.

- `src/config.py` detects the environment (`colab` / `kaggle` / `local`), resolves `PROJECT_ROOT` and `DATA_ROOT` centrally, holds the class mapping and seeds, and selects the device (`cuda` → `mps` → `cpu`).
- Local Jupyter (Apple M4, 16 GB RAM, MPS; no CUDA) is used for development, data inspection, EDA, preprocessing and evaluation.
- Google Colab GPU is used for model training; Kaggle GPU is the backup. The training notebooks print the actual GPU model/memory and library versions at the start of every session and write them to the experiment log.
- On Colab, the repository is cloned/pulled into `/content/deep-learning-domain-shift`; raw training data may live on Drive or `/content/data`, while the test set always comes from the repository. Notebook 00 will contain the environment/Colab bootstrap cell.
- Notebook 01 (Part A) validates the frozen phone test set. Training data source audit, cleaning, grouping/splitting and EDA will be added in the next stages.

**Planned notebook order:** `00_Project_Setup` → `01_Data_Collection_and_EDA` → `02_Preprocessing_and_Splitting` → `03_Scratch_CNN` → `04_ResNet18_FineTuning` → `05_Statistical_Evaluation` (contains the single guarded FINAL TEST EVALUATION cell) → `06_Calibration_and_Selective_Prediction` → `07_Error_Analysis` → `08_Final_Results` (includes the one-cell inference demo).

---

## Environment used for this test-set build

- macOS 26.6.2, Apple M4, 16 GB RAM, MPS available, CUDA unavailable.
- Python 3.12.9, torch 2.14.0, torchvision 0.29.0, pillow 13.0.0, pillow-heif 1.9.0, numpy 2.2.6, pandas 2.3.3.
- Pinned requirements: see `requirements.txt`.

## Data sources and licenses

Training data has not been downloaded yet. The approved strategy is Wikimedia Commons (primary, all 10 classes) + Open Images V7 (additional, 8 boxable classes), with Fruits-360 only as a documented fallback. Every training image's source, author, license and URL will be recorded in `data/manifests/sources.csv` before training.
