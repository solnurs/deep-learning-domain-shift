# DEVELOPMENT_LOG — DSSC5113 Deep Learning Domain Shift

**Файл:** `docs/DEVELOPMENT_LOG.md`
**Создан:** 2026-12-20 (в ходе documentation handoff; до этого отдельного development log в репозитории не существовало).
**Назначение:** хронология этапов, задач, файлов, проверок и git-коммитов.

## Соглашения

- **Дата:** локальная дата работ (2026-12-20); где известны точные временные метки — в UTC (указано явно).
- **Реконструкция:** записи о работах до handoff реконструированы 2026-12-20 из git history, закоммиченных файлов, сохранённых артефактов и локальных session records предыдущих агентов. Это не contemporaneous записи; они явно помечены как **RECONSTRUCTED**. Если информация не установлена — указано «не зафиксировано». Прошлая история задним числом не переписывалась: записи только суммируют подтверждённые факты.
- **Текущая запись** о documentation handoff добавлена 2026-12-20 и не является реконструкцией.
- **Формат полей:** Date · Stage · Task · Files inspected · Files created · Files modified · Tests performed · Test results · Git commit (если был) · Important decisions · Remaining work.
- **Правило:** никаких commit/push без отдельного разрешения пользователя; phone test не открывается; private docs и session records не коммитятся.

---

## 2026-12-20 — Setup, phone test set build & freeze (Phases 1–3) — RECONSTRUCTED

- **Date:** 2026-12-20 (commit timestamps 10:51–11:22 +05:00).
- **Stage:** Phase 1–3 / test-set build & lock.
- **Task:** аудит assignment и окружения; сбор/подготовка phone test set; санитизация; freeze в публичном GitHub до обучения.
- **Files inspected:** официальный assignment PDF (6 стр.); локальное окружение (macOS, Apple M4, 16 GB RAM, MPS, Python 3.12.9, torch 2.14.0, torchvision 0.29.0); исходные фото test set (HEIC, 200 шт., 10 классов × 20, 5 specimens × 4 lighting; iPhone 15 Pro Max; 3024×4032; capture dates 2026-12-17…19); локальные данные/документы (детали не зафиксированы в repo).
- **Files created:** `README.md`, `requirements.txt`, `.gitignore`, `src/config.py`, `src/__init__.py`, `notebooks/01_Data_Collection_and_EDA.ipynb`, `data/test_phone/**` (200 санитизированных JPEG 1200×1600 q92 RGB без EXIF; `manifest.csv`; `SHA256SUMS`).
- **Files modified:** — (первый commit).
- **Tests performed:** notebook 01 Part A (clean execution): 200/200 изображений читаются; 10 классов × 20; 5 specimens/class; 50 на каждое условие; 0 exact duplicates; 0 true near-duplicates (pHash; ближайшие пары — разные объекты); 0/200 JPEG с EXIF; `SHA256SUMS` 201/201 OK.
- **Test results:** все проверки notebook 01 пройдены; тест-сет заморожен; манифест SHA-256 `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`; lock commit `8a4e26329ac746583fa85641ecec1643b6148b10`, tag `test-set-lock`.
- **Git commit:** `48d0d29` (setup), `8a4e263` (freeze; tag), `8220011` (record lock hash in README), `2e8bd9b` (README status fix).
- **Important decisions:** fixed 10-class mapping; телефонный test set — 200 фото, 10×20, 5 specimens × 4 lighting, background/angle coupled to lighting by design; санитизированные копии коммитятся, оригиналы приватно вне repo; test set read-only, оценивается один раз после фиксации решений.
- **Remaining work:** нет training data; источник и сбор web-датасета.

---

## 2026-12-20 — Source audit & training dataset build (Phase 2, Steps 1–2b) — RECONSTRUCTED

- **Date:** 2026-12-20 (commit timestamps 11:23–13:35 +05:00).
- **Stage:** Phase 2 + Step 1 / 1b / 1c / 2 / 2b.
- **Task:** аудит источников; screening; скачивание; full-resolution QC; duplicate/leakage audit; финальный top-up до ≥100 на класс.
- **Files inspected:** исходные metadata/дампы Open Images V7 и Wikimedia Commons; кэшированные thumbnails; манифесты (точный перечень inspected-файлов в repo не зафиксирован).
- **Files created:** `data/manifests/source_audit_commons.csv` (7,184 rows), `source_audit_openimages.csv` (4,636 rows); `step1_candidate_shortlist.csv`, `step1_screening_rejections.csv`, `step1_screening_summary.json`; `step2_download_log_*.csv`, `step2b_download_log_*.csv`; `step2_final_manifest.csv` (1,146 rows), `step2_rejected_audit.csv` (182 rows), `step2_summary.json`; raw images/crops в `data/raw/` (gitignored, ~1.1 GB).
- **Files modified:** `README.md` (разделы данных/QC/labeling); (другие детали не зафиксированы).
- **Tests performed:** screening 1,111 + top-up 217; download originals 1,325/1,328 (3 OI orange failures: все Flickr size variants); OI crop validation (4% margin, min 224×224, no upscaling; 78+7 rejected); second visual QC (72+15 rejected); title-conflict audit (6 shallots rejected); exact duplicate (1 removed); pHash duplicate audit (≤8 groups, 9–14 manual review, all 60 pairs reviewed); test leakage check (SHA-256 + pHash).
- **Test results:** 1,146 accepted (OI 585, Commons 561); все 10 классов ≥100; 0 exact/≤8 pHash совпадений с test set (min distance 11); 0 unresolved duplicate pairs; test set не изменялся.
- **Git commit:** `f00560e`, `7ae9ee7`, `083aa6f`, `aca74f4`, `2875873`.
- **Important decisions:** только Open Images V7 + Wikimedia Commons; Fruits-360 и др. не использовались; расширение датасета остановлено; QC-правила (§4.4 handoff); группы G001–G009; 1,146 — финальный пул.
- **Remaining work:** group-aware split, preprocessing, EDA.

---

## 2026-12-20 — Notebook 01 documentation pass (commit `254c052`) — RECONSTRUCTED

- **Date:** 2026-12-20 (commit 13:55 +05:00).
- **Stage:** documentation / notebook 01.
- **Task:** задокументировать notebook 01 (Objective, Methodology, Inputs/outputs, Parameters, Interpretation, Conclusion, Part B note, References), перезапустить clean execution; проверить test-set integrity; создать локальные private-заметки вне репозитория.
- **Files inspected:** `README.md`, notebook 01, manifests, git status/log.
- **Files created:** — (в repo); локальные private-заметки вне репозитория (не коммитятся).
- **Files modified:** `notebooks/01_Data_Collection_and_EDA.ipynb` (markdown; re-executed cleanly, 11 cells, 0 errors).
- **Tests performed:** `nbconvert --execute` notebook 01; `git diff --quiet test-set-lock -- data/test_phone`; `shasum -a 256 -c SHA256SUMS`.
- **Test results:** notebook executed cleanly; test set identical to lock; 201 OK / 0 bad.
- **Git commit:** `254c052`.
- **Important decisions:** none methodological.
- **Remaining work:** Stage 3 split/preprocessing.

---

## 2026-12-20 — Stage 3: group-aware split & preprocessing (commit `2507a67`) — RECONSTRUCTED

- **Date:** 2026-12-20 (commit 14:23 +05:00).
- **Stage:** Stage 3.
- **Task:** проверить final manifest; построить group-aware train/val split по pre-declared rule; выполнить 29 integrity checks; определить preprocessing/augmentation; задокументировать; проверить determinism.
- **Files inspected:** `data/manifests/step2_final_manifest.csv` (1,146 rows), view files (1,146), test manifest/SHA256SUMS.
- **Files created:** `src/data.py`, `notebooks/02_Preprocessing_and_Splitting.ipynb` (33 cells), `data/manifests/train.csv` (917×30), `data/manifests/val.csv` (229×30), `data/manifests/split_info.json`.
- **Files modified:** `README.md` (Stage 3 section, status, layout).
- **Tests performed:** fold diagnostics для 5 folds; eligibility rule; class chi², class×source chi²; source-share deviations; 29 integrity checks (unique IDs, zero overlap, exact coverage, zero group overlap, paths decode, zero SHA-256 dup, cross-split pHash ≤8 = 0, test separation, SHA256SUMS 201/201, test identical to lock); determinism повторным запуском notebook 02; synthetic letterbox check.
- **Test results:** fold 0 selected (eligible {0,1,3,4}); train 917 / val 229; train OI 467 / Commons 450; val OI 118 / Commons 111; 29/29 PASS; cross-split pHash ≤8 = 0 (min 10; 6 pairs 10–12 re-inspected — не связаны); min pHash к test = 11; повторный запуск дал идентичные SHA-256 split-файлов.
- **Git commit:** `2507a67`.
- **Important decisions:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, target `class_name`, groups `group_id`, fold 0 by class/source-balance rule (D023); preprocessing letterbox 224 + ImageNet norm для обеих моделей, augmentation hflip 0.5 / rotation ±15° / ColorJitter(0.2,0.2,0.2,0.02), eval deterministic (D024); pHash: использовать `phash_recomputed` вместо неполного/устаревшего `phash_view` (D025); borderline cross-split pairs 10–12 re-inspected, группы не менялись (D026).
- **Remaining work:** hypothesis pre-registration, model code, training.

---

## 2026-12-20 — Stage 4A/4B: pre-registration, models, training pipeline, tests, notebook 03 — RECONSTRUCTED

- **Date:** 2026-12-20 (sessions ~09:02–11:54 UTC; commits 15:48, 16:06, 16:54 +05:00).
- **Stage:** Stage 4A/4B.
- **Task:** hypothesis pre-registration; реализовать ScratchCNN и ResNet-18; training pipeline (config, seeding, checkpointing, resume, logging, verification); тесты; Colab notebook 03; затем — экстренное сокращение compute budget до 5 epochs и архивация stale runs.
- **Files inspected:** `docs/hypothesis_preregistration.md` drafts, `src/config.py`, `src/data.py`, frozen manifests, test-set lock docs.
- **Files created:** `docs/hypothesis_preregistration.md` (v1.0 → v1.1), `src/models.py`, `src/train.py`, `tests/test_training_pipeline.py`, `notebooks/03_Training_Runs.ipynb`.
- **Files modified:** `notebooks/03_Training_Runs.ipynb` (dependency-check fix; 5-epoch assertion/stale-run notes), `src/train.py` (archive stale runs; strict config-hash/epoch-budget identity), `tests/test_training_pipeline.py` (updated approved config + regression checks), `docs/hypothesis_preregistration.md` (Amendment log v1.1).
- **Tests performed:** технические тесты pipeline (58 checks в `2cc1f5f`; после `03d217c` — 70 checks: architectures, config, metrics/helpers, manifests/dataset, reproducibility/output check, resume/checkpointing, epochs_since_best NLL tie regression, stale old-config migration); notebook 03 dependency check fixed (`np`/`pd` aliases).
- **Test results:** 58/58 на момент `2cc1f5f` (по сообщению commit); 70/70 после `03d217c` (подтверждено повторно в handoff 2026-12-20); notebook 03 dependency check исправлен.
- **Git commit:** `2cc1f5f` (Stage 4A/4B), `b4da94f` (notebook 03 fix), `03d217c` (5 epochs + archive; HEAD).
- **Important decisions:** pre-registration v1.0 до обучения; H1–H4 и decision rules; training config: AdamW, LR 1e-3/1e-4, wd 1e-4, bs 32, CrossEntropyLoss, CosineAnnealingLR, eta_min 1e-6, FP32, no AMP, no early stopping, seeds 0/1/2; best-checkpoint rule (val Macro-F1 → lower NLL → earlier epoch); Amendment v1.1: 5 epochs / T_max 5 для обеих моделей (time constraint; before any result reported; hypotheses unchanged); новый config hash, старые artifacts в `experiments/runs_archive/`; config hashes `359bd07b…` (scratchcnn), `06750eba…` (resnet18).
- **Remaining work:** обучение 6 runs в Colab.

---

## 2026-12-20 — Six training runs in Google Colab + verification (no git commit) — RECONSTRUCTED

- **Date:** 2026-12-20 (UTC 12:06:44–14:11:29; старый 30-epoch run: 11:40–11:47 UTC, archived 12:06:43 UTC).
- **Stage:** Training / Phase 9–11.
- **Task:** обучить 6 approved runs (E0/E1 × seeds 0,1,2) на Colab GPU с сохранением на Google Drive; проверить результаты Sections 10–11 notebook 03; перенести artifacts локально.
- **Files inspected:** notebook 03, frozen `train.csv`/`val.csv`, raw data (на Drive/Colab).
- **Files created:** `experiments/runs/{scratchcnn_seed0..2,resnet18_seed0..2}/` (`config.json`, `history.csv`, `run_status.json`, `val_predictions.csv`, `best_model.pt`, `last_checkpoint.pt`); `experiments/experiment_log.csv`; `experiments/runs_archive/scratchcnn_seed0__oldcfg-d23da6c1__20261220T120642Z/` + `experiment_log_superseded.csv`. Локальные копии перенесены пользователем вручную (Google Drive локально недоступен).
- **Files modified:** notebook 03 outputs/metadata в локальной рабочей копии (Colab execution; код ячеек идентичен HEAD); untracked.
- **Tests performed:** notebook 03 Section 10 (progress) и Section 11 (results verification: 9 checks × 6 runs = 54); независимый read-only аудит предыдущего агента (20 checks/run + 7 global).
- **Test results:** все 6 runs completed (5/5 epochs; best epoch: ScratchCNN 5/5/5, ResNet-18 5/4/4); **54/54 verification checks PASS**; независимый аудит — 0 несоответствий; метрики из `val_predictions.csv` совпадают с `run_status.json`; phone test не использовался.
- **Git commit:** нет (результаты и outputs остались untracked / на Drive).
- **Important decisions:** обучение строго по amended 5-epoch config; старый 1-epoch run архивирован и исключён; training artifacts не смешивать; никаких обращений к test set.
- **Remaining work:** независимая проверка/синхронизация; Stage 6.

---

## 2026-12-20 — Independent read-only audit of training runs (no git commit) — RECONSTRUCTED

- **Date:** 2026-12-20 (UTC ~14:43–14:44).
- **Stage:** verification (после переноса artifacts локально).
- **Task:** read-only проверка структуры и целостности всех шести runs, experiment_log, manifest-соответствия.
- **Files inspected:** `experiments/experiment_log.csv`; шесть `experiments/runs/<run_id>/{config.json,history.csv,run_status.json,val_predictions.csv}`; `data/manifests/val.csv`; `src/train.py`; `experiments/runs_archive/`.
- **Files created:** — .
- **Files modified:** — .
- **Tests performed:** per run: status/completed epochs/history order/config hash/best epoch rule/best_model metadata/last_checkpoint/val_predictions (229 rows, unique IDs, no missing, manifest match, prob sums, confidence=max, y_pred=argmax, metric recompute); global: experiment_log 6 rows consistency, archive isolation, config identity.
- **Test results:** все 6 runs PASS; 20 checks/run + 7 global; 0 несоответствий; `best_model.pt`/`last_checkpoint.pt` присутствуют; `runs_archive` изолирован.
- **Git commit:** нет.
- **Important decisions:** none.
- **Remaining work:** Stage 6 validation analysis.

---

## 2026-12-20 — Stage 6: validation-only analysis (no git commit at the time) — RECONSTRUCTED

- **Date:** 2026-12-20 (UTC ~14:46–14:48).
- **Stage:** Stage 6.
- **Task:** анализ validation results для E0/E1 только по сохранённым `val_predictions.csv` (+ `history.csv` для overfitting); общие метрики, per-class, confusion matrices, confidence, calibration diagnostics, seed variability; отчет; без phone test.
- **Files inspected:** шесть `experiments/runs/<run_id>/val_predictions.csv`, шесть `history.csv`, `val.csv` (read-only).
- **Files created:** — (отчёт представлен в чате; при handoff сохранён в `docs/stage6_validation_analysis.md`).
- **Files modified:** — .
- **Tests performed:** пересчёт Accuracy, Macro Precision/Recall/F1, Weighted F1, NLL, Brier, ECE15/10/20; per-seed и mean ± SD; парные разницы; per-class precision/recall/F1; confusion matrices per seed и aggregate; confidence stats correct/incorrect; high-confidence errors; seed agreement; train/val dynamics.
- **Test results:** ScratchCNN Macro-F1 0.6271 ± 0.0242, Accuracy 0.6332 ± 0.0200, NLL 1.1349 ± 0.0254, Brier 0.5286 ± 0.0122, ECE15 0.1502 ± 0.0102; ResNet-18 Macro-F1 0.9419 ± 0.0025, Accuracy 0.9403 ± 0.0025, NLL 0.2099 ± 0.0069, Brier 0.0962 ± 0.0019, ECE15 0.0574 ± 0.0043; Δ Macro-F1 +0.3147 ± 0.0253; high-confidence errors ≥0.90: только ResNet-18, все onion→potato; phone test не открывался.
- **Git commit:** нет.
- **Important decisions:** Stage 6 — описательный, только web validation; никаких выводов о phone domain; temperature scaling/selective не выполнялись; ECE трактовать осторожно (bins/sample size).
- **Remaining work:** Stage 7 planning & implementation.

---

## 2026-12-20 — Stage 7: planning approval & notebook 04 implementation (no git commit) — RECONSTRUCTED

- **Date:** 2026-12-20 (UTC 15:04–15:21).
- **Stage:** Stage 7 (implementation only).
- **Task:** изучить preregistration v1.1; подготовить план Stage 7 (только validation: calibration, temperature scaling, selective prediction, risk–coverage, frozen decisions); после approval пользователя создать `notebooks/04_Calibration_and_Selective_Prediction.ipynb` (Sections 0–9) с markdown, формулами, таблицами, графиками и verification checks; локальные syntax/structure и synthetic tests; **без** запуска на реальных validation predictions.
- **Files inspected:** `docs/hypothesis_preregistration.md`, `README.md`, `src/train.py` (config hash), заголовки/структура `val_predictions.csv`, frozen manifests.
- **Files created:** `notebooks/04_Calibration_and_Selective_Prediction.ipynb` (23 cells: 12 md + 11 code; без outputs; SHA-256 `1b528d0f95d551d25c794954bc430b41d00509433058750a47ed6cee90904131`). Вспомогательные файлы вне repo: `/tmp/build_nb04.py`, `/tmp/test_nb04_synthetic.py` (не коммитятся).
- **Files modified:** — (repo); `notebooks/03_Training_Runs.ipynb` не редактировался (в рабочем дереве уже была его Colab-версия с outputs до создания notebook 04).
- **Tests performed:** nbformat/структура/синтаксис; synthetic unit tests helper-функций (NLL, Brier, ECE binning, temperature fitting + grid check + boundary + log-prob cross-check, paired bootstrap NLL/ECE, selective operating point/ties, risk–coverage, AURC prereg + tie-aware, `validate_prediction_frame` mutations).
- **Test results:** **218 passed, 0 failed** (только синтетические массивы в памяти; реальные `val_predictions.csv` и phone test не использовались); nbformat валиден; notebook не запускался на реальных данных.
- **Git commit:** нет.
- **Important decisions (утверждены пользователем до реализации):** temperature scaling primary input — сохранённые `logits_0..9`, cross-check через log-probabilities из `prob_*`; H3a включает conditional paired-bootstrap 95% CI для ΔNLL и ΔECE (10,000, seed 2026, paired, T* fixed; пометка fit-consistency, не generalization CI); AURC — secondary, prereg formula с deterministic tie-break по manifest order + tie-aware step-curve sensitivity; canonical frozen decisions path — `experiments/calibration/decisions.json` (не дублировать в `results/`); selective primary — uncalibrated confidence, secondary — temperature-scaled, primary threshold остаётся по uncalibrated.
- **Remaining work:** запустить notebook 04 вручную в Google Colab (CPU); перенести 7 outputs в локальный `experiments/calibration/`; read-only аудит; зафиксировать Stage 7 как completed только после фактического выполнения и проверки.

---

## 2026-12-20 — Documentation handoff (repo audit + docs creation) — CURRENT ENTRY

- **Date:** 2026-12-20.
- **Stage:** Documentation handoff (между Stage 7 implementation и Stage 7 execution).
- **Task:** провести read-only аудит repository/документации/артефактов/локальных agent logs; подготовить единый handoff-документ, development log и восстановленный Stage 6 report; зафиксировать факты, противоречия и открытые вопросы; **не** менять код, артефакты, test set, preregistration, README; не делать commit/push; не запускать Stage 7/обучение/phone test/CLIP.
- **Files inspected:**
  - git state (`git status -sb`, `git log --oneline --decorate -30`, `git branch -a`, `git remote -v`, `git show --stat`, `git diff`, `git tag`, `git for-each-ref`, `git fsck --dangling`, `git check-ignore`, `git ls-files`);
  - `README.md`, `.gitignore`, `requirements.txt`, `docs/hypothesis_preregistration.md` (v1.1 + amendment log);
  - `notebooks/01…04` (структура, источник, outputs, nbformat, ссылки на test set);
  - `src/config.py`, `src/data.py` (обзор), `src/models.py`, `src/train.py` (config, config hash, verification helpers), `tests/test_training_pipeline.py`;
  - `src/calibration.py`, `tests/test_calibration.py` — появились во время handoff (20:51–20:52) от параллельного процесса; прочитаны, запущены их synthetic tests (см. ниже); не создавались и не изменялись этим агентом;
  - `data/manifests/train.csv`, `val.csv`, `split_info.json`, `step2_final_manifest.csv` (обзор), `data/test_phone/manifest.csv`, `SHA256SUMS`;
  - `experiments/experiment_log.csv`; шесть `experiments/runs/<run_id>/{config.json,history.csv,run_status.json,val_predictions.csv}` (проверка содержимого); `experiments/runs_archive/` (config/status/имена/размеры);
  - локальные private-документы вне repo (`PROJECT_STATE.md`, `DECISIONS.md`, `PROGRESS_LOG.md`, `DATASET_DOCUMENTATION.md`, `NEW_CHAT_HANDOFF.md` — только чтение, оценка актуальности);
  - локальные session records предыдущих агентов (Stage 4–7: извлечены Stage 6 report, Stage 7 plan/approval/final report);
  - временные helper-файлы `/tmp/build_nb04.py`, `/tmp/test_nb04_synthetic.py` (чтение/запуск synthetic tests).
- **Files created (untracked; commit не выполнялся):**
  - данным агентом: `docs/PROJECT_HANDOFF.md` — master handoff (22 раздела + статус/правила/проверки); `docs/DEVELOPMENT_LOG.md` — этот файл; `docs/stage6_validation_analysis.md` — Stage 6 report, сохранённый дословно с provenance-заголовком;
  - **не** данным агентом (появились параллельно во время handoff, 20:51–20:52): `src/calibration.py` (helper-функции Stage 7), `tests/test_calibration.py` (220 synthetic checks) — untracked; не изменялись и не коммитились; зафиксированы как `[OPEN]` в handoff §12.7/§20.2.
- **Files modified:** существующие файлы репозитория **не изменялись** (включая README, preregistration, notebooks, src, tests, manifests, experiments, data/test_phone).
- **Tests performed (documentation/read-only checks):**
  - `git diff --quiet test-set-lock -- data/test_phone`; `shasum -a 256 -c SHA256SUMS` в `data/test_phone/`;
  - SHA-256 `train.csv`, `val.csv`, `split_info.json`, `manifest.csv`, notebooks 03/04; подсчёт строк/колонок; проверка `split_info.json` (29 checks; group counts; fold diagnostics);
  - пересчёт Macro-F1, Accuracy, NLL, Brier по шести `val_predictions.csv` и сверка с `run_status.json`/Stage 6 report; проверка `softmax(logits)` vs `prob_*`, `confidence`, `y_pred`, `candidate_id`/`y_true` vs `val.csv`, config hash;
  - проверка nbformat/структуры/outputs notebooks 01–04; отсутствие абсолютных путей домашней директории и username в outputs; сравнение исходного кода ячеек notebook 03 с HEAD;
  - `python3 tests/test_training_pipeline.py`;
  - `python3 /tmp/test_nb04_synthetic.py` (только синтетические массивы);
  - `python3 tests/test_calibration.py` (новый файл, появившийся во время handoff; только in-memory synthetic arrays);
  - поиск артефактов calibration/CLIP в repo/Documents/Downloads (не найдены); проверка доступности Google Drive локально (не смонтирован).
- **Test results:**
  - test set идентичен `test-set-lock`; `SHA256SUMS` 201 OK / 0 bad; `manifest.csv` SHA-256 = `3d2f8427…`;
  - `train.csv` 917×30, `val.csv` 229×30; SHA-256 `693c32d1…` / `4582ace7…` / `74885f39…`; 29/29 checks; 1,138 group_id; 8 multi-image groups; group overlap 0;
  - notebooks 01–04: nbformat OK; 01 (7 executed), 02 (15 executed), 03 (11 executed, 0 errors), 04 (0 executed, 0 outputs); локальных путей в outputs нет; notebook 03 cell sources identical to HEAD;
  - все 6 `val_predictions.csv` валидны (229 rows, совпадение с manifest, softmax diff ≤ ~5.2e-8); пересчитанные метрики совпадают с `run_status.json` и Stage 6 report;
  - `tests/test_training_pipeline.py`: **70/70 PASS** (exit 0);
  - synthetic tests notebook 04: **218 passed, 0 failed**;
  - `tests/test_calibration.py`: **220/220 PASS** (6.1 s), реальные predictions/phone test не используются; notebook 04 SHA-256 не изменился (`1b528d0f…`), notebook 04 не импортирует `src/calibration.py`;
  - `experiments/calibration/`, `predictions/`, `results/`, `weights/` отсутствуют/пусты; CLIP-артефактов нет; Google Drive локально недоступен.
- **Git commit:** нет (ожидается review/approval пользователя).
- **Important decisions:**
  - методологических решений не принималось; никакие расхождения не исправлялись молча — все зафиксированы в `docs/PROJECT_HANDOFF.md` §18.3 и §20.2;
  - Stage 6 report сохранён в repo (`docs/stage6_validation_analysis.md`) для context recovery, дословно;
  - статус вынесен в начало `docs/PROJECT_HANDOFF.md`; отдельный `STATUS.md` не создавался (в repo не было status-файла; дублировать не стали); `README.md` не редактировался (устаревший статус и CLIP-scope зафиксированы как open issues);
  - прошлые записи этого лога — реконструкция по подтверждённым источникам; не установленные детали помечены;
  - новые файлы `src/calibration.py` / `tests/test_calibration.py`, появившиеся во время handoff, не изменялись и не коммитились; их происхождение/статус — `[OPEN]` (handoff §20.2 п.15).
- **Remaining work:** review пользователем; подтвердить статус конкурентных файлов `src/calibration.py`/`tests/test_calibration.py`; при approve — commit docs (и решение по остальным untracked файлам); затем Stage 7 execution в Google Colab (notebook 04) → перенос 7 outputs в `experiments/calibration/` → read-only аудит. Дальнейшие этапы — `docs/PROJECT_HANDOFF.md` §21–§22.

---

*Конец `docs/DEVELOPMENT_LOG.md`.*

---

## 2026-12-21 — Post-handoff commits, Stage 7 execution, Stage 8 audits and remediation — ADDENDUM (contemporaneous record)

> **Note (supersedes the "CURRENT ENTRY" label):** The previous entry `2026-12-20 — Documentation handoff (repo audit + docs creation) — CURRENT ENTRY` documents the state at the time of that handoff and remains unchanged. It is no longer the current state; this addendum records subsequent events and current status. Commits listed below have timestamps 2026-12-20 22:02–22:58 +05:00; the Stage 7 calculation artifacts carry timestamp 2026-12-20T17:29:41Z (= 22:29 +05:00); the Stage 8 audits and remediation were carried out on 2026-12-20/2026-12-21 (this entry written 2026-12-21). No phone-test data was accessed in any of these steps.

- **Date:** 2026-12-21 (addendum; covers work of 2026-12-20 evening and 2026-12-21).
- **Stage:** Post-Stage 7 execution, Stage 8 audit (8.1–8.5) and remediation.
- **Task:** record the five commits after `03d217c`; document Stage 7 calibration implementation/execution; summarize Stage 8 audits; document the provenance-only fix; list current open questions and next steps.

### Later commits (after `03d217c`)

- `93dbd8a` (2026-12-20 22:02:20 +05:00) — "Finalize calibration and selective prediction workflow": adds `src/calibration.py` (Stage 7 helper functions), `tests/test_calibration.py` (318 synthetic checks) and the updated `notebooks/04_Calibration_and_Selective_Prediction.ipynb` importing `src.calibration`; also added `docs/PROJECT_HANDOFF.md` to the commit (later removed from git in `cc0de27`). Verified in the audit: files present, `tests/test_calibration.py` 318/318 PASS, notebook imports `src.calibration`.
- `f83f5bb` (2026-12-20 22:14:05 +05:00) — "Save training notebook outputs and results": executed `notebooks/03_Training_Runs.ipynb` with outputs (verification output: "All 54 verification checks passed for completed runs").
- `579e297` (2026-12-20 22:27:00 +05:00) — "Adapt notebook 04 for local Jupyter execution": notebook 04 adapted to run locally (local project root detection, no Colab/Drive dependency, outputs under `experiments/calibration/`, kernel metadata `jupyter-ds`, guard against overwriting existing decisions).
- `95d3527` (2026-12-20 22:47:51 +05:00) — "Finalize research notebooks and results": renamed `notebooks/01_Data_Collection_and_EDA.ipynb` → `notebooks/01_Phone_Test_Set_Validation.ipynb`; updated notebooks 03 and 04; committed the executed notebook 04 with outputs. (The local absolute paths in four notebook 04 stream outputs were discovered in Stage 8.4 and remediated in the remediation step below.)
- `cc0de27` (2026-12-20 22:58:55 +05:00) — "Remove internal research handoff documents": removed `docs/PROJECT_HANDOFF.md` from git and added `.gitignore` entries for `docs/PROJECT_HANDOFF.md` and `docs/stage6_validation_analysis.md`.

### Stage 7 calibration implementation and execution (validation only)

- **Implementation:** Stage 7 helpers in `src/calibration.py`; synthetic tests `tests/test_calibration.py` — **318/318 PASS** (re-run 2026-12-20; in-memory synthetic arrays only, no phone test). Notebook 04 imports `src.calibration` and runs with 11/11 code cells executed, 0 errors.
- **Execution:** notebook 04 executed locally (VS Code/Jupyter) on 2026-12-20 at 22:29 +05:00 (17:29:41 UTC); seven artifacts written to `experiments/calibration/`: `decisions.json`, `temperatures.json`, `thresholds.json`, `calibration_metrics.csv`, `selective_metrics.csv`, `reliability_data.csv`, `audit_report.json`. The Stage 7 audit reported **57/57 checks passed** (54 original + 3 final-audit-integrity), `all_passed = true`, `phone_test_used = false`.
- **Key results (validation only):** T* = 0.672923 / 0.670006 / 0.713751 (ScratchCNN seeds 0–2) and 0.653270 / 0.603260 / 0.738270 (ResNet-18 seeds 0–2), all interior to the search bounds; τ (primary uncalibrated max-softmax, 20th percentile linear) = 0.332474 / 0.334034 / 0.335156 and 0.831946 / 0.782032 / 0.819335; validation coverage 183/229 = 0.799127, 0 ties at τ. NLL, ECE15 and Brier decrease for all six runs after applying T*; argmax/accuracy/Macro-F1 unchanged (change exactly 0). H3a conditional paired-bootstrap NLL CI upper < 0 for all six runs (classification "conditional fit-consistency check passed"); ECE classification: improved for 4 runs (ScratchCNN seeds 0, 2; ResNet-18 seeds 1, 2), "no detectable change" for 2 runs (ScratchCNN seed 1; ResNet-18 seed 0). H3a is a conditional fit-consistency check, not a generalization interval; H3b and H4 on the phone test were not evaluated.
- **Artifact verification (Stage 8.3):** independent recomputation reproduced all calibration/selective/reliability values and the H3a bootstrap CIs (B=10,000, seed 2026, percentile linear, T* fixed) — 174/174 per-run checks passed; the six scientific artifacts were not modified in Stage 8.

### Stage 8.1–8.5 audit outcomes

- **8.1 Repository audit:** branch `main`, HEAD `cc0de27` synced with `origin/main`; only untracked files (`docs/DEVELOPMENT_LOG.md`, `experiments/`, plus Stage 8 reports); test set identical to `test-set-lock`.
- **8.2 Training artifact audit: PASS** — 282/282 per-run checks (47 × 6 runs); configs, histories, checkpoint selection, validation predictions, metric reproduction and experiment log verified; old 30-epoch run isolated in `experiments/runs_archive/`; no phone-test references. Seed summary: ScratchCNN Macro-F1 0.627145 ± 0.024189; ResNet-18 0.941876 ± 0.002542.
- **8.3 Calibration artifact audit: PASS** — 174/174 per-run checks plus global checks; 57/57 audit report checks; `phone_test_used = false`; hashes matched. Non-blocking findings documented (e.g. absence of explicit checkpoint identifiers in `decisions.json`; bootstrap parameters recorded in preregistration/code rather than in artifacts).
- **8.3 provenance-only fix (authorised by user):** in `experiments/calibration/audit_report.json`, the 19 absolute local paths in `inputs` were replaced with repository-relative paths; no other content changed (19-line diff); all 19 relative paths exist; no local username/paths remain; the six other calibration artifacts and all scientific values unchanged; `files_sha256` unchanged and still matches. `audit_report.json` SHA-256 changed `f5a48b864ecad23cea4ee3c7057743f7dce016de521ac6c3f79c9b9f0ff23863` → `f0b36fdd571cb583681421d79f11e436ce4637d3030a1b7dc1c5c4d1a3647b1a`.
- **8.4 Public repository preparation: NOT READY at audit time; remediation performed 2026-12-21** (see below). Blocking findings were: (a) 13 local absolute path strings in four stream outputs of the committed notebook 04; (b) `README.md` materially outdated (status "training has not started", old notebook names/plan, Stage-3-only environment, missing Stage 4B–7 results/reproduction instructions); (c) `.gitignore` did not cover `experiments/runs_archive/` (archived `.pt` files); plus untracked Stage 6/7 artifacts, missing weights packaging and missing raw-data/reproducibility documentation. No credentials or API keys were found; third-party author e-mails in tracked source-audit CSVs are public attribution metadata.
- **8.5 Development Log review: PASS as historical record; addendum required** — reconstructed entries are clearly marked, commit references valid, old failed/archived run documented, numeric claims verified, no private information in the log; it was stale after the handoff (five later commits and Stage 7 execution missing) — addressed by this append-only addendum.
- **Remediation (2026-12-21, no git add/commit/push performed):**
  - `notebooks/04_Calibration_and_Selective_Prediction.ipynb`: added `display_path()` helper; print statements and the frozen-decisions guard message now print repository-relative paths; the four affected stream outputs were normalized to relative paths (`Project root: .`, `experiments/...`, `data/manifests/val.csv`). Calibration logic, calculations, outputs other than those path lines, cell count, execution counts and metadata unchanged; all code cells compile; no local home-directory path prefix or username remains in the notebook.
  - `.gitignore`: added `experiments/runs_archive/` (archive checkpoints and superseded log no longer appear as untracked).
  - `README.md`: updated to the actual project state (models, training config/seeds, preprocessing, Stage 6/7 validation results, calibration/selective artifacts, actual notebooks 01–04, source code and tests, environments including Colab training vs local analysis, reproduction instructions for available stages, reproducibility limitations for raw data/checkpoints, CLIP status as planned exploratory only, phone test explicitly not evaluated).
  - `docs/DEVELOPMENT_LOG.md`: this append-only addendum (old entries including the historical "CURRENT ENTRY" label are unchanged).
  - Frozen scientific artifacts (`experiments/calibration/*`, run configs/history/status/val_predictions, manifests, preregistration) were not modified in this remediation; no training/inference was run; no checkpoints loaded; `data/test_phone/` not accessed.

### Open questions / remaining work (as of 2026-12-21)

- Public staging and commit of the remediation plus the small Stage 6/7 artifacts (`experiments/calibration/*`, `experiments/runs/*/{config.json,history.csv,run_status.json,val_predictions.csv}`, `experiments/experiment_log.csv`, `docs/DEVELOPMENT_LOG.md`) requires separate user approval; **no commit has been made**. Stage 8 is not yet declared closed.
- Guarded final phone-test evaluation notebook/code does not exist yet; H1, H2, H3b and H4 phone-test analyses are pending. The phone test set remains untouched at `test-set-lock`.
- Weights packaging (GitHub Release/link + SHA-256) is not done; `weights/` is empty; raw training data (≈1.1 GB) is not in GitHub and has no download script.
- Stage 10–13 deliverables pending: figures, error analysis/failure gallery, negative result, one-cell inference demo, report, slides.
- CLIP (E2) exploratory experiment not started; requires a dated preregistration amendment and separate protocol document before any implementation/evaluation; H1–H4 unchanged.
- Provenance notes for the final evaluation: `decisions.json` does not explicitly store checkpoint epoch/path (resolve from `run_status.json`/`val_predictions.csv::checkpoint_epoch`); bootstrap parameters (B=10,000, seed 2026) live in the preregistration and `src/calibration.py` rather than in the artifacts; canonical decisions path is `experiments/calibration/decisions.json` (preregistration text mentions `results/decisions.json`).

---

*Конец `docs/DEVELOPMENT_LOG.md` (addendum добавлен 2026-12-21).*

---

## 2026-12-21 — Stage 9.2 — CLIP Zero-Shot Implementation and Evaluation

- **Objective:** implement the exploratory E2 experiment (CLIP ViT-B/32 zero-shot classification) strictly according to `docs/clip_exploratory_protocol.md` v1.1 and `docs/preregistration_amendment_clip_2026-12-21.md` v1.1, and evaluate it **only** on the web validation split `data/manifests/val.csv` (229 images). Not part of confirmatory H1–H4; does not replace E0/E1; no phone-domain conclusions.
- **Implementation details:** created `src/clip_model.py` (prompt hash, processor verification, model revision/weight hashes, logit-scale checks, L2-normalized embeddings, cosine similarity, zero-shot pass, formula check, metrics, prediction validation, confusion-matrix plot) and `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb` (25 cells: 14 markdown + 11 code; 11/11 code cells executed, 0 errors; 16/16 pre-declared verification checks passed). Inference: `model.eval()`, `torch.no_grad()`, float32, AMP off, batch size 32, seed 2026, device `mps`; two identical passes.
- **Model ID and resolved revision:** `openai/clip-vit-base-patch32` (OpenAI CLIP ViT-B/32 weights, Hugging Face Transformers 5.27.0); resolved Hub revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`; weights loaded from the local cache at this pinned revision (`weights_source = local_cache`). Weight file `pytorch_model.bin` (605,247,071 bytes), SHA-256 `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f`; auxiliary config/tokenizer hashes recorded in `experiments/clip/config.json` and `run_metadata.json`.
- **Frozen prompt configuration:** exactly 10 prompts, one per class, in canonical class_id order 0–9: `a photo of an apple`, `a photo of a banana`, `a photo of a bell pepper`, `a photo of a carrot`, `a photo of a cucumber`, `a photo of a lemon`, `a photo of an onion`, `a photo of an orange`, `a photo of a potato`, `a photo of a tomato`. Prompt-list SHA-256 `edff5ead5a1499f6d73e273ade5291e2419624cc073fa315a5133c98a89b7778`. No prompt ensembling, no prompt tuning, no synonym/plural variants, no changes after evaluation start.
- **Preprocessing:** official CLIP preprocessing verified from the loaded `CLIPProcessor`/`CLIPImageProcessor` defaults: RGB; resize shortest edge to 224 (bicubic, `resample=3`); center crop 224×224; rescale 1/255; normalize mean `(0.48145466, 0.4578275, 0.40821073)`, std `(0.26862954, 0.26130258, 0.27577711)`; tokenizer max length 77. ImageNet normalization and letterboxing were not used for CLIP.
- **Logit calculation:** `logits = cosine_similarity × exp(model.logit_scale)`; raw `model.logit_scale` = 4.605170249938965, `exp(model.logit_scale)` = 100.00000639508755 (finite; exponentiated value positive), recorded in `config.json`, `metrics.json`, `run_metadata.json`. Formula verified against model-provided logits (`transformers.CLIPModel.forward`, `logits_per_image`) on the first 32 validation images: max absolute difference 4.735e-06 (tolerance 1e-3) — PASS. No temperature scaling, calibration or logit-scale tuning; softmax outputs are not calibrated probabilities and CLIP NLL is exploratory and not directly comparable to E0/E1 NLL.
- **Validation dataset:** `data/manifests/val.csv` — 229 images, 10 classes (support 19/25/19/27/20/20/22/24/32/21 for class_id 0–9), manifest SHA-256 `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f`. Only web validation images (`data/raw/...` paths from `val.csv`) were read; training images and `data/test_phone/` were not used.
- **Main results (web validation only, n=229):** Accuracy **0.947598** (0.9475982532751092), Macro Precision 0.947184 (0.9471835007203999), Macro Recall 0.946506 (0.946505540998962), Macro-F1 **0.945563** (0.9455631403326585), exploratory NLL **0.203895** (0.2038951988496086). Timings: model+processor loading 2.075 s; inference pass 1 6.332 s (27.65 ms/image); pass 2 5.579 s. Comparison with existing E0/E1 web-validation results (means of stored per-seed `run_status.json` values, not recomputed): E0 Accuracy 0.633188 / Macro-F1 0.627145; E1 0.940320 / 0.941876; E2 0.947598 / 0.945563. Interpretation: highest observed validation Accuracy/Macro-F1 among the three models, small advantage over E1, not statistical superiority, different paradigms/preprocessing, small validation set, no phone-domain generalisation.
- **Reproducibility checks:** two identical passes → predicted labels identical (True), `max |Δsimilarity| = 0.0` (tolerance 1e-5), no NaN/Inf, 10-class ordering preserved; 229 rows with unique `candidate_id`s matching `val.csv`; all 10 cosine similarities and all 10 logits saved per image; `y_pred = argmax(similarity)`; metrics recomputed from saved `val_predictions.csv` equal `metrics.json`; JSON artifacts read back equal in-memory objects; 16/16 verification checks PASS.
- **Created artifacts:** `experiments/clip/config.json`, `experiments/clip/val_predictions.csv`, `experiments/clip/metrics.json`, `experiments/clip/confusion_matrix.png`, `experiments/clip/run_metadata.json`; plus `src/clip_model.py` and `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb`. Separate directory from E0/E1 artifacts; no mixing.
- **Integrity checks:** snapshot of all E0/E1 run metadata, validation predictions, calibration artifacts, `experiments/experiment_log.csv` and `docs/hypothesis_preregistration.md` identical before/after E2 inference; the seven frozen calibration artifact SHA-256 values match the expected hashes (Stage 8.3 post-fix); CLIP protocol (`e2f3cca3…`) and amendment (`06032c27…`) unchanged. No E0/E1 metrics were recomputed and no calibration was applied to E2.
- **Explicit confirmations:** E0/E1 implementations, training configuration, checkpoints, validation predictions and calibration artifacts were **not modified**; `data/test_phone/` was **not accessed** (`phone_test_accessed = false`, no `test_phone` references in E2 artifacts, only validation images read); no phone-test inference or conclusions.

## 2026-12-21 — Stage 9.3 — Documentation and Pre-Commit Audit

- **Objective:** document E2 accurately and prepare a controlled pre-commit review. No `git add`/`commit`/`push` was performed; no inference was run; no experimental outputs, protocol/amendment, preregistration, E0/E1 or calibration artifacts were modified.
- **README changes:** updated the E2 scope/status statement and current-status bullets; extended repository layout (CLIP protocol/amendment docs, notebook 05, `src/clip_model.py`, `experiments/clip/`); added the section "E2 — CLIP ViT-B/32 Zero-Shot Classification" with subsections: 5.1 objective, 5.2 model/revision, 5.3 frozen prompts, 5.4 preprocessing, 5.5 similarity/logits with calibration caveat, 5.6 dataset, 5.7 results + E0/E1/E2 comparison + interpretation limits, 5.8 reproducibility (revision, weight SHA-256, prompts/hash, inference config, timings, artifacts/notebook/source links), 5.9 limitations and next steps; updated Notebooks, Source code, Environments (transformers stack), Reproducing available stages (E2), and Reproducibility/data availability (E2 artifacts exist; phone test still not evaluated). Removed outdated "CLIP not implemented" statements; confirmatory H1–H4 and phone-test status remain unchanged.
- **Development Log changes:** appended the Stage 9.2 and Stage 9.3 entries; historical content preserved byte-for-byte (append-only).
- **Documentation consistency checks:** README metrics match `experiments/clip/metrics.json` to 6 decimals; model revision/weight SHA-256/prompts/preprocessing/logit scale match `config.json`/`run_metadata.json`; relative references resolve to existing files; README and Development Log agree on E2 status (exploratory, web validation only, no phone-domain conclusions); no statement claims CLIP is unimplemented or that phone-test evaluation occurred.
- **Git status inspection (read-only):** branch `main`, HEAD `cc0de27`; no staged files; modified tracked files: `.gitignore`, `README.md`, `notebooks/04_Calibration_and_Selective_Prediction.ipynb`; untracked: `docs/DEVELOPMENT_LOG.md`, `docs/clip_exploratory_protocol.md`, `docs/preregistration_amendment_clip_2026-12-21.md`, `experiments/` (calibration, runs metadata/predictions, experiment_log, clip), `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb`, `src/clip_model.py`. Internal `STAGE8_*.md` reports, checkpoints, archive runs, raw data and internal docs are ignored by `.gitignore`.
- **Files intended for the next commit (proposed, not staged):**
  - modified tracked files: `.gitignore`, `README.md`, `notebooks/04_Calibration_and_Selective_Prediction.ipynb`;
  - new documentation/code/notebook files: `docs/DEVELOPMENT_LOG.md`, `docs/clip_exploratory_protocol.md`, `docs/preregistration_amendment_clip_2026-12-21.md`, `notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb`, `src/clip_model.py`;
  - new experiment artifacts: `experiments/experiment_log.csv`; `experiments/calibration/{decisions.json,temperatures.json,thresholds.json,calibration_metrics.csv,selective_metrics.csv,reliability_data.csv,audit_report.json}`; for each of `scratchcnn_seed0`, `scratchcnn_seed1`, `scratchcnn_seed2`, `resnet18_seed0`, `resnet18_seed1`, `resnet18_seed2`: `experiments/runs/<run_id>/{config.json,history.csv,run_status.json,val_predictions.csv}`; `experiments/clip/{config.json,val_predictions.csv,metrics.json,confusion_matrix.png,run_metadata.json}`.
  - excluded: pretrained CLIP weights (not in repo), `*.pt`/`*.pth` checkpoints, `experiments/runs_archive/`, `data/raw/`, `data/test_phone/` (frozen, already tracked — no modifications), `STAGE8_*.md`, `docs/PROJECT_HANDOFF.md`, `docs/stage6_validation_analysis.md`, caches/OS files.
- **Remaining blockers:** no commit yet (awaiting explicit approval); weights packaging (Release/link + SHA-256) and raw-data download documentation still pending; guarded final phone-test evaluation pipeline and H1–H4 phone-test analyses not implemented; `requirements.txt` does not pin the E2 transformer stack (documented in README/artifacts); residual local path strings in git history of commit `95d3527` accepted without rewrite; report/slides/one-cell demo pending.

---

*Конец `docs/DEVELOPMENT_LOG.md` (Stage 9.2/9.3 entries appended 2026-12-21).*

---

## 2026-12-21 — Stage 9.5 — Dependency Reproducibility Audit (read-only)

- **Task:** comprehensive read-only audit of the project's Python dependency environment after the Stage 9.4 commit (`9e3807b2d962f0d83979a6611e927b8b38371e90`). No files were modified, no packages installed/upgraded/downgraded, no inference was run, `data/test_phone/` was not accessed, and no Git write operations were performed.
- **Inspected:** `requirements.txt` (9 exact pins); README environment documentation; source/test/notebook imports (`src/*.py`, `tests/*.py`, notebooks 01–05); installed package metadata in the active local interpreter (Python 3.12.9) and the historical `jupyter-ds` venv; artifact-recorded environments (`experiments/calibration/audit_report.json`, `experiments/clip/config.json` and `run_metadata.json`, `experiments/runs/*/config.json`, `experiments/experiment_log.csv`, notebook 03 dependency output).
- **Confirmed findings:** (1) `requirements.txt` covers the 9 local base pins only; the E2 direct stack (`transformers==5.27.0`, `huggingface_hub==2.6.0`, `safetensors==0.8.0`) and constrained transitive dependencies are not pinned there; (2) notebook/dev tooling (`IPython`, `ipykernel`, `nbformat`, `nbconvert`) is not pinned; (3) Stage 7 calibration artifacts were produced in a different historical local environment (`jupyter-ds` kernel: Python 3.12.9, numpy 2.4.2, pandas 3.0.1, scipy 1.17.1, scikit-learn 1.8.0, torch 2.11.0, torchvision 0.26.0, pillow 12.1.1, matplotlib 3.10.8), while `audit_report.json` records only Python 3.12.9/numpy 2.4.2/pandas 3.0.1/scipy 1.17.1/scikit-learn 1.8.0/device mps; (4) actual Colab training environment was Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, numpy 2.4.6, pandas 2.2.3, PIL 13.0.0, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0; run configs record python/torch/torchvision/CUDA/GPU but not the small-library versions (visible only in notebook 03 output); (5) `requirements.txt` must not be installed into the preconfigured Colab CUDA runtime; (6) `pillow-heif==1.9.0` is not imported by tracked source/tests/notebooks (optional/legacy for historical HEIC preparation); (7) no Python version pin and no transitive pins/lockfile.
- **Compatibility checks:** all direct packages' `Requires-Python` allow Python 3.12.9 and 3.13.18; `torchvision==0.29.0` requires `torch==2.14.0` exactly (pins consistent); installed metadata satisfies `transformers==5.27.0` constraints (hub 2.6.0, tokenizers 0.23.3, regex 2026.9.10, PyYAML 6.0.3, tqdm 4.67.3, packaging 25.0, typing-extensions 4.15.0, kernels 0.19.1, safetensors 0.8.0); NumPy 2.x ranges compatible; no direct-dependency conflicts in the active environment. Unrelated global-environment conflicts and a shadowed older Pillow dist-info were noted as non-project hygiene issues.
- **Verdict:** PASS WITH CONDITIONS. Recommended architecture: Option C — separate environment files (local base, CLIP add-on, dev/notebook tooling, documented Colab environment).
- **Integrity:** HEAD remained `9e3807b2d962f0d83979a6611e927b8b38371e90`; working tree clean; no files changed; no packages changed.

## 2026-12-21 — Stage 9.6 — Environment Architecture Implementation

- **Task:** implement the approved Option C environment architecture on top of Stage 9.5 without touching frozen experiments, source code, notebooks, methodology, data or packages. No packages were installed/upgraded/downgraded; no inference was run; `data/test_phone/` was not accessed; no Git add/commit/push was performed.
- **Files created:** `requirements-clip.txt` (local E2 CLIP environment: `-r requirements.txt`, direct pins `transformers==5.27.0`, `huggingface_hub==2.6.0`, `safetensors==0.8.0`, critical constrained transitive pins `tokenizers==0.23.3`, `regex==2026.9.10`, `PyYAML==6.0.3`, `tqdm==4.67.3`, `packaging==25.0`, `typing-extensions==4.15.0`, `kernels==0.19.1`); `requirements-dev.txt` (local notebook tooling: `-r requirements.txt`, `ipython==9.6.0`, `ipykernel==7.0.0`, `nbformat==5.10.4`, `nbconvert==7.16.6`; `jupyter` meta-package intentionally omitted); `requirements-colab.txt` (documented observed Colab supplemental versions `numpy==2.4.6`, `pandas==2.2.3`, `pillow==13.0.0`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `matplotlib==3.10.0`; deliberately no `torch`/`torchvision` pins; comments document Python 3.13.18, preinstalled torch 2.14.1+cu130 / torchvision 0.29.1+cu130, CUDA 13.0, replacement risk and runtime verification guidance).
- **Files modified:** `requirements.txt` (header comments only — all nine existing version pins unchanged, including `pillow-heif==1.9.0` documented as optional/legacy); `README.md` (new "Environments and dependency files" section: file table, Environments A–D, historical Stage 7 environment, Colab CUDA protection/verification, Jupyter kernel selection; Reproducing section updated to reference the requirements files and kernel/install requirements); `docs/DEVELOPMENT_LOG.md` (this append-only entry plus the Stage 9.5 entry).
- **Transitive dependency rationale:** only constrained/critical transitives supported by actual package metadata were pinned (see comments in `requirements-clip.txt`); unbounded transitives (e.g. typer, click, filelock, fsspec, hf-xet, httpx2, requests) remain pip-resolved. `requirements-colab.txt` documents observed versions but does not attempt to reproduce Colab's preinstalled CUDA stack.
- **Verification performed (static/metadata only):** checked all four requirements files for valid syntax, `-r` references and duplicate/contradictory pins; verified every pinned version matches the Stage 9.5 recorded/installed versions (local base, CLIP stack, dev tools; Colab file matches notebook 03 observed values); verified `requirements-clip.txt` declared versions satisfy `transformers==5.27.0` metadata constraints and Python version requirements; verified `requirements-colab.txt` contains no `torch`/`torchvision`; verified README relative links/commands and kernel descriptions; verified Development Log historical prefix preserved byte-for-byte; verified protected artifact hashes unchanged and only approved files differ in `git status`.
- **Not performed (pending):** actual package installation, clean-venv creation, `pip install` dry-run/resolution from PyPI, and runtime re-execution of notebooks were NOT performed in this stage (installation/changes were prohibited). Whether pinned versions install cleanly on a fresh environment / Colab remains to be tested separately.
- **Integrity:** HEAD remained `9e3807b2d962f0d83979a6611e927b8b38371e90`; frozen artifacts, source code, notebooks, data and checkpoints unchanged; no packages installed or modified; no Git write operations.

---

*Конец `docs/DEVELOPMENT_LOG.md` (Stage 9.5/9.6 entries appended 2026-12-21).*
