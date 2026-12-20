# PROJECT_HANDOFF — DSSC5113 Deep Learning Domain Shift

**Документ:** `docs/PROJECT_HANDOFF.md`
**Версия:** 1.0 — documentation handoff
**Дата:** 2026-12-20
**Статус:** актуально для локального состояния репозитория на HEAD `03d217c` + незакоммиченные изменения рабочего дерева, описанные в §17.
**Назначение:** единая точка входа для нового AI-агента или человека, который продолжает проект без памяти предыдущих сессий.

**Метки достоверности, используемые в документе:**

- `[VERIFIED]` — проверено в ходе аудита 2026-12-20 чтением файлов / командами (результаты проверок перечислены в §0.4 и в `docs/DEVELOPMENT_LOG.md`).
- `[REPORTED]` — взято из существующего отчёта или артефакта предыдущего этапа; в этом аудите не пересчитывалось (указано, откуда именно).
- `[PLAN]` — запланировано, но не выполнено.
- `[OPEN]` — нерешённый вопрос или развилка, требующая решения пользователя; не решать самостоятельно.

---

## 0. Как пользоваться этим документом

### 0.1. Текущий статус (at-a-glance)

| Компонент | Статус | Доказательство / где смотреть |
|---|---|---|
| Data & split (Stage 3) | **COMPLETED** | commit `2507a67`; `data/manifests/{train.csv, val.csv, split_info.json}`; 29/29 integrity checks `[VERIFIED]` |
| Hypothesis pre-registration | **COMPLETED** (v1.0 → amendment v1.1) | `docs/hypothesis_preregistration.md`; amendment log — 5 epochs; commit `03d217c` |
| Training E0/E1, seeds 0/1/2 (6 runs) | **COMPLETED** | `experiments/runs/*`; `experiments/experiment_log.csv`; 54/54 verification checks в notebook 03 Sections 10–11 `[REPORTED]`; 70/70 technical tests `[VERIFIED]` |
| Stage 6 — validation analysis | **COMPLETED** | только web validation; полный отчёт — `docs/stage6_validation_analysis.md` |
| Stage 7 — calibration & selective prediction | **IMPLEMENTED (refactor + optimization + follow-up), NOT EXECUTED** | `notebooks/04_Calibration_and_Selective_Prediction.ipynb` — 22 cells (11 md + 11 code), **348 Python LOC**, 0 outputs/execution_count, untracked; helpers in `src/calibration.py`; `tests/test_calibration.py` **318/318 PASS**; final audit **57 checks** (54 original + 3 integrity, 10 groups); Selective Macro-F1 implemented; boundary rule refined; `experiments/calibration/` отсутствует `[VERIFIED]` |
| E2 CLIP zero-shot (exploratory) | **PLANNED / NOT STARTED / BLOCKED на preregistration amendment** | CLIP явно исключён в pre-registration v1.1 и README; нужен dated amendment до любой оценки CLIP |
| Phone test set (200 фото) | **NOT EVALUATED** | phone test не использовался; test set заморожен (tag `test-set-lock`), integrity 201/201 OK `[VERIFIED]` |
| Failure gallery, negative result, report, slides, demo, weights | **NOT STARTED** | `predictions/`, `results/`, `weights/` пусты `[VERIFIED]` |
| Следующее техническое действие | **Stage 7 execution в Google Colab** | см. §12, §22 |

### 0.2. Порядок чтения для нового агента

1. **Этот файл** (`docs/PROJECT_HANDOFF.md`) — состояние, ограничения, артефакты, следующие шаги.
2. **`docs/hypothesis_preregistration.md`** (v1.1) — утверждённый протокол H1–H4, estimands, bootstrap, правила решений, amendment log. Это главный методологический источник; менять его нельзя.
3. **`docs/DEVELOPMENT_LOG.md`** — хронология работ, выполненные проверки, что и когда создано/изменено.
4. **`docs/stage6_validation_analysis.md`** — полный отчёт Stage 6 (только web validation, 229 изображений).
5. Markdown-описания notebooks `notebooks/01…04` и `README.md` (внимание: статус в README устарел, см. §18 и §20).
6. Только при необходимости: локальные private-заметки вне репозитория (см. §16 и §18; они **устарели после Stage 3** и **не должны коммититься**).

### 0.3. Жёсткие правила проекта (не нарушать)

1. Не менять Research Question, class mapping, архитектуры E0/E1, training configuration, frozen split и preprocessing.
2. Не переобучать модели и не менять checkpoints/training artifacts.
3. **Не открывать phone test set и не запускать на нём evaluation** до единственной guarded финальной оценки после фиксации всех решений. Никаких решений (temperature, threshold, prompts, model selection, hyperparameters) по phone test.
4. `data/test_phone/` — read-only: никаких изменений файлов, имён, меток, пережатия. Разрешены только read-only проверки целостности/leakage.
5. Не менять `docs/hypothesis_preregistration.md` самостоятельно. Любое изменение протокола — только отдельным dated amendment с approval пользователя.
6. CLIP (E2) — только exploratory; не начинать implementation/оценку до отдельного dated preregistration amendment; H1–H4 и сравнение E0/E1 не меняются из-за CLIP.
7. Не запускать реальные calibration computations вне предусмотренного Colab-запуска notebook 04; не менять notebook 04 без согласования.
8. Не делать `git commit`/`push` без отдельного разрешения. Не выполнять разрушительные git-операции (`reset`, `checkout`, `clean`, `rebase`). Не удалять старые артефакты/документацию.
9. Не коммитить private-заметки, credentials, raw-данные, `.pt`-checkpoints, локальные абсолютные пути с username.
10. Не выдумывать результаты, метаданные, логи; разделять факты `[VERIFIED]`, отчёты `[REPORTED]`, планы `[PLAN]` и открытые вопросы `[OPEN]`.
11. Не исправлять методологические решения молча: любое расхождение фиксируется в документации/отчёте и выносится пользователю.
12. Один канонический notebook на этап в GitHub (без локальных/Colab-копий в репозитории).

### 0.4. Что именно проверено в этом документационном аудите (2026-12-20)

- `git status -sb`, `git log`, `git branch -a`, `git remote -v`, git tags/refs; HEAD `03d217c` == `origin/main`.
- Test-set lock: `git diff --quiet test-set-lock -- data/test_phone` → identical; `shasum -a 256 -c SHA256SUMS` → 201 OK / 0 bad; SHA-256 `manifest.csv` = `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`.
- `data/manifests/train.csv` (917 × 30) и `val.csv` (229 × 30); SHA-256 `train` = `693c32d1…`, `val` = `4582ace7…`, `split_info.json` = `74885f39…`; `split_info.json`: 29/29 checks, `all_passed=true`; unique `group_id` = 1,138, 8 multi-image groups размера 2, group overlap 0.
- Notebooks: nbformat валиден для 01–04; 01 (11 cells, 7 executed), 02 (33 cells, 15 executed), 03 (24 cells, 11 executed, 0 errors, outputs в рабочем дереве), 04 (**22 cells, 11 markdown + 11 code, 348 Python LOC**, 0 executed, 0 outputs); в outputs нет абсолютных путей домашней директории и username.
- `notebooks/03_Training_Runs.ipynb` в рабочем дереве: исходный код ячеек **идентичен HEAD**; изменения — только outputs/metadata (Colab execution); SHA-256 рабочей версии `984bda92…`.
- `notebooks/04_Calibration_and_Selective_Prediction.ipynb`: SHA-256 `d41a9223df1042cec318de4aadb75ca810e2892cca3841fe52ec36838a9e871a` (после оптимизации и follow-up); untracked; не запускался.
- Шесть `experiments/runs/<run_id>/val_predictions.csv`: 229 строк, 229 уникальных `candidate_id`, порядок и `y_true` совпадают с `val.csv`, `confidence = max(prob)`, `y_pred = argmax`, `max |softmax(logits) − prob| ≈ 3.6e-8…5.2e-8`; конфиг-хеши совпадают с `run_status.json`; пересчитанные из предсказаний Macro-F1/Accuracy/NLL/Brier совпадают с `run_status.json` и со Stage 6 report (таблица в §10).
- `python3 tests/test_training_pipeline.py` → **70/70 PASS**, exit 0.
- Синтетические тесты: `python3 tests/test_calibration.py` → **318/318 PASS** (220 original checks сохранены как первые 220 + 98 добавленных в ходе оптимизации/follow-up; только in-memory synthetic arrays; реальные predictions и phone test не используются); `python3 tests/test_training_pipeline.py` → **70/70 PASS**; synthetic baseline-vs-optimized dry-run → см. §0.5 и §12.4.
- Поиск артефактов: `experiments/calibration/`, `predictions/`, `results/`, `weights/` отсутствуют/пусты; файлов `decisions.json`, `temperatures.json`, `thresholds.json`, `calibration_metrics.csv`, `selective_metrics.csv`, `reliability_data.csv`, `audit_report.json` нигде в Documents/Downloads не найдено; CLIP-артефактов нет.
- Google Drive локально недоступен (`~/Library/CloudStorage` пуст, `~/Google Drive*` отсутствует); локальные копии `experiments/` перенесены пользователем вручную.
- Безопасные проверки не изменяли код, артефакты, test set, preregistration; данным агентом созданы только файлы в `docs/` (этот документ, `DEVELOPMENT_LOG.md`, `stage6_validation_analysis.md`).
- **Историческое примечание:** во время handoff (20:51–20:52) в рабочем дереве появились untracked `src/calibration.py` и `tests/test_calibration.py`; они вошли в Stage 7 refactor/optimization: notebook 04 теперь импортирует `src.calibration`, `tests/test_calibration.py` содержит 318 synthetic checks. Актуальный статус — §0.5 и §12; исходный срез §0.4 (220/220) сохранён только как исторический.


### 0.5. Актуальный снимок Stage 7 (обновлено 2026-12-20 после оптимизации Notebook 04 и follow-up)

- **Notebook 04:** `notebooks/04_Calibration_and_Selective_Prediction.ipynb` — 22 cells (11 markdown + 11 code), **348 Python LOC**, 0 outputs, `execution_count = null` (не запускался); reusable helpers вынесены в `src/calibration.py`; synthetic tests — в `tests/test_calibration.py`; notebook импортирует 34 имени из `src.calibration`.
- **Tests:** `python3 tests/test_calibration.py` → **318/318 PASS** (до добавления boundary tests было 283/283; +35 boundary checks); `python3 tests/test_training_pipeline.py` → **70/70 PASS**; synthetic baseline-vs-optimized dry-run: все 7 output-файлов созданы, JSON identical except timestamps, CSV identical (`calibration_metrics.csv` 6×41, `selective_metrics.csv` 12×17, `reliability_data.csv` 135×11), 54/54 original audit checks identical, audit 57/57 PASS (10 groups); old-vs-new equivalence — 0 discrepancies на неизменённых полях/функциях (см. §12.4).
- **Final audit:** **57 checks** = **54 original checks** (сохранены дословно, сгруппированы в 9 логических групп) + **3 final-audit-integrity** checks (группа 10); compact 10-row PASS/FAIL summary и `audit_details()` для деталей; `audit_report.json` содержит `checks` (с `group`/`origin`), `groups`, `files_sha256`, `n_original_checks=54`, `n_checks=57`.
- **Selective Macro-F1:** implemented как secondary metric (`selective_macro_f1` в `selective_operating_point`: fixed labels `0..9`, `zero_division=0`, `NaN` при пустом accepted set; сохраняется в `selective_metrics.csv` для primary и secondary rows и отображается в compact tables); primary H4 metrics и decision rules не изменены.
- **Boundary optimum (refined Option A, 2026-12-20):** valid interior optimum — finite T* строго внутри `[0.05, 50]`; boundary optimum — T* достигает 0.05 или 50 в пределах только численного tolerance (`TEMPERATURE_TOL = 1e-8` in log T — pre-registered optimizer tolerance); широкая классификация `abs(logT - log_bound) < 0.01` удалена; `boundary_hit` сохранён как diagnostic flag; boundary optimum оценивается тем же pre-registered H3a правилом; только non-finite/out-of-bounds T* маркируется `invalid temperature`. Optimizer bounds/objective/ftol/gtol/maxiter/dense-grid не менялись.
- **Frozen decisions path:** canonical **`experiments/calibration/decisions.json`** (Colab: `MyDrive/deep-learning-domain-shift/experiments/calibration/decisions.json`; local mirror: `experiments/calibration/decisions.json`); documented implementation decision в §12.8; legacy-ссылки preregistration на `results/decisions.json` описывают ту же роль/содержимое; дубликат в `results/` не создаётся.
- **Stage 7 status:** implementation complete (refactor + optimization + follow-up), **execution NOT STARTED**; `experiments/calibration/` отсутствует; phone test не открывался.

---

## 1. Project overview

- **Курс:** DSSC5113 — Deep Learning, Final Project — Individual Deep Learning Project.
- **Опция:** Option A — *Can you trust your model outside the lab?*
- **Репозиторий:** `https://github.com/solnurs/deep-learning-domain-shift` (public), ветка `main`.
- **Локальный путь:** корень репозитория (относительные пути в документе даны от него). Абсолютные локальные пути с username в документ не включаются.
- **Домен:** классификация 10 классов фруктов и овощей.
- **Модели (confirmatory):**
  - **E0 ScratchCNN** — CNN с random initialization, 4 conv-блока, 391,466 параметров (см. §7).
  - **E1 ResNet-18** — torchvision ResNet-18 с ImageNet-1K V1 pretrained weights, full fine-tuning, 11,181,642 параметров.
  - Seeds `0, 1, 2` для каждой модели — 6 основных runs.
- **Primary metric:** Macro-F1.
- **E2 CLIP Zero-Shot** — планируемый **exploratory** эксперимент, ещё не начат; в pre-registration v1.1 CLIP исключён, требуется отдельный dated amendment (§13).
- **Основные вопросы исследования:** domain shift (web → phone) и надёжность confidence (calibration, temperature scaling, selective prediction).
- **Требования официального assignment (кратко):** собственный phone test set ≥200 фото, замороженный в public GitHub до обучения; from-scratch baseline + fine-tuned pretrained; ≥3 seeds; paired bootstrap для сравнения моделей; independent bootstrap для domain drop; calibration (reliability diagram, ECE before/after temperature scaling, температура только на validation); selective prediction; failure gallery ≥12 ошибок; ≥1 честный negative result; experiment log; reproducibility; weights/доступная ссылка; one-command/one-cell inference demo; report 1–2 страницы; slides ≤5; defense 8–10 минут.
- **Дедлайн/дата экзамена:** `[OPEN]` в доступных документах не зафиксирована (ранее отмечалось TBD).

---

## 2. Research question

Утверждённый вопрос — **не переформулировать и не заменять**:

> **"How much does an image classifier lose when it moves from web images to real phone photos, and can it tell when it is unsure?"**

---

## 3. Research objectives

Из `docs/hypothesis_preregistration.md` §2 (v1.1; гипотезы не менялись при amendment):

1. **Quantify the domain drop** — оценить падение Macro-F1 при переходе от web validation (229) к phone test (200) для E0 и E1 с 95% CI (**H1**).
2. **Compare the models** — оценить преимущество E1 над E0 по phone-test Macro-F1 на одних и тех же фото с paired-bootstrap 95% CI по трём seeds (**H2**).
3. **Calibration** — fit temperature только на validation; проверить, что она снижает validation NLL и не меняет labels/accuracy; сообщить, переносится ли эффект на phone test (может улучшить, быть нейтральным или ухудшить) (**H3**).
4. **Selective prediction** — проверить, улучшает ли abstention по low-confidence (правило выбрано только на validation) selective accuracy относительно full-coverage accuracy на phone test; negative result допустим (**H4**).
5. **Reproducibility** — каждое число выводимо из сохранённых предсказаний; единственная guarded финальная оценка на test set после фиксации всех решений.

### Сводка гипотез и правил (детали — в preregistration §§4–10)

| Гипотеза | Estimand | Метрика | Resampling / CI | Decision rule |
|---|---|---|---|---|
| **H1** (domain shift, обе модели) | seed-averaged $\bar D_m = \frac{1}{3}\sum_s[\text{MacroF1}_{val}(m,s)-\text{MacroF1}_{phone}(m,s)]$ | Macro-F1 | **Independent bootstrap**: раздельно resample validation (229) и phone (200); B=10,000; seed 2026; percentile 2.5/97.5 linear | Supported для модели, если $\bar D_m>0$ и lower CI > 0; fully supported — для обеих, partially — для одной; contrary — upper CI < 0; иначе inconclusive |
| **H2** (E1 vs E0) | seed-averaged paired difference $\bar\Delta = \frac{1}{3}\sum_s[\text{MacroF1}_{phone}(E1,s)-\text{MacroF1}_{phone}(E0,s)]$ | Macro-F1 | **Paired bootstrap** по 200 phone photos: одни и те же индексы для обеих моделей и всех seeds; B=10,000; seed 2026; percentile | Supported, если $\bar\Delta>0$ и lower CI > 0; contrary — upper CI < 0; иначе inconclusive. Seed-heterogeneity — отдельный описательный анализ, не меняет primary verdict |
| **H3a** (validation temperature scaling) | $\text{NLL}_{after}-\text{NLL}_{before}$ и $\text{ECE}_{after}-\text{ECE}_{before}$ на validation; $T^*$ fixed | NLL, ECE15 | Paired bootstrap по 229 validation images, те же индексы before/after; B=10,000; seed 2026; $T^*$ held fixed | **Conditional fit-consistency check** (не generalization CI): CI для ΔNLL целиком < 0, $T^*$ finite/in bounds, $T^*\not\approx1$ ($|T^*-1|>0.01$ и NLL improvement ≥ $10^{-4}$). ECE: improved / worsened / no detectable change по conditional CI. $T^*$ никогда не fit на phone test |
| **H3b** (phone transfer) | $\Delta$ NLL / ECE / Brier after − before на phone test с frozen $T^*$ | NLL, ECE15, Brier | Paired bootstrap по 200 phone photos | Описательно: improved / worsened / no detectable change; no directional promise |
| **H4** (selective prediction) | seed-averaged $\Delta_{SA} = \text{SA}(\tau)-\text{FA}$ на phone test | Accuracy | Paired bootstrap по 200 phone photos; $\tau$ frozen; B=10,000; seed 2026; boundary convention: если $|A|=0$, SA=0; degeneracy rule: если $B_0\ge1\%$ (≥100/10,000) для любого seed или observed coverage=0 → not estimable/inconclusive at τ | Supported, если $\Delta_{SA}>0$ и lower CI > 0; contrary — upper CI < 0; иначе inconclusive; coverage всегда отчётится |

Примечание: H3b и phone-части H1/H2/H4 **ещё не выполнялись** (phone test не открывался).

---

## 4. Dataset description

### 4.1. Web training data (final, frozen)

- **Источники:** Open Images V7 — **585** изображений (8 boxable-классов; нет lemon/onion), Wikimedia Commons — **561** изображение (все 10 классов). Итого **1,146** принятых изображений. Fruits-360 и другие источники не использовались.
- **Лицензии:** Open Images — все CC BY 2.0 (crops из оригиналов); Wikimedia Commons — CC BY-SA 361, CC BY 101, CC0 66, public domain 33. Attribution, license URL, source page URL, original URL сохранены в `data/manifests/step2_final_manifest.csv` и в `train.csv`/`val.csv`.
- **Raw data:** `data/raw/` (gitignored, ~1.1 GB; оригиналы OI, Commons и OI crops). В репозитории не распространяются.
- **Финальный manifest:** `data/manifests/step2_final_manifest.csv` (1,146 строк, 23 колонки: provenance, license, attribution, URLs, crop coords, hashes, `group_id`).
- **Rejected audit:** `data/manifests/step2_rejected_audit.csv` (182 записи с причинами).
- **Дополнительные manifest-файлы:** `source_audit_commons.csv` (7,184 rows), `source_audit_openimages.csv` (4,636 rows), `step1_candidate_shortlist.csv` (1,111), `step1_screening_rejections.csv` (1,597), `step1_screening_summary.json`, `step2_download_log_*.csv`, `step2b_download_log_*.csv`, `step2_summary.json`, `step2_rejected_audit.csv`.

### 4.2. Fixed class mapping (не менять)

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

### 4.3. Accepted counts по классам (итог после Step 1c/2b)

| Класс | Всего | Open Images | Commons |
|---|---:|---:|---:|
| apple | 102 | 102 | 0 |
| banana | 102 | 102 | 0 |
| bell_pepper | 106 | 56 | 50 |
| carrot | 152 | 95 | 57 |
| cucumber | 112 | 25 | 87 |
| lemon | 100 | 0 | 100 |
| onion | 135 | 0 | 135 |
| orange | 109 | 84 | 25 |
| potato | 121 | 14 | 107 |
| tomato | 107 | 107 | 0 |
| **Total** | **1,146** | **585** | **561** |

### 4.4. Правила QC (кратко; подробно — README и manifest)

- Только raw, whole, unprocessed produce; target object clearly visible; никаких illustrations/art/processed dishes; mixed-class images отклоняются (например, multi-target OI "Ratatouille ingredients" удалён из bell_pepper/tomato); ambiguous species/colour отклоняются.
- Open Images: bbox non-depiction, non-group, not truncated/occluded, bbox ≥5% изображения; crop с 4% margin, без upscaling, минимум 224×224 px; crop coords и размер записаны.
- Wikimedia Commons: полноразмерные оригиналы; проверка размеров/читаемости; title-conflict audit (lime, clementine, chili, zucchini, shallot, cooked, salad и т.п.); второй visual QC после скачивания.
- Дубликаты: exact SHA-256 — оставляется canonical (1 дубликат удалён: `commons_5f63c49d00fa` → canonical `commons_a18b1e03d6a0`); pHash (64-bit DCT) ≤8 → общий `group_id` (не автоудаление); пары 9–14 просмотрены вручную; автор не является основанием для grouping.
- Leakage к phone test: 0 exact и 0 pHash ≤8 совпадений; минимальная pHash-дистанция к test set = 11.
- **Известные ограничения данных:** source–class confounding (apple/banana/tomato — только OI; lemon/onion — только Commons); малые размеры классов (100–152); OI views — bbox crops, Commons views — full originals; 3 OI-кандидата не скачались и не заменялись.

---

## 5. Dataset split and leakage prevention

### 5.1. Frozen train/validation split (Stage 3)

- **Метод:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, target `class_name`, groups `group_id`. Все 5 folds проверены; правило выбора fold зафиксировано заранее: eligible, если все 10 классов в validation, |val% − 20| ≤ 2 pp, class-count chi-square p > 0.05 (описательно), min class val ≥ 15. Среди eligible {0,1,3,4} выбран fold с минимальным максимумом per-class source-share deviation (pp) от full pool по mixed-source классам; ties → lower fold.
- **Выбран fold 0:** 917 train / 229 validation (80.02% / 19.98%). Fold 2 исключён (min class val 11).
- **Fold 0 диагностика:** val n=229 (19.98%), min class val 19, chi² class 5.67 (p≈0.77), chi² class×source 7.81, max source-share deviation 10.3 pp.
- **Источники:** train OI 467 / Commons 450; validation OI 118 / Commons 111.
- **Per-class train / validation:**

| class | train | val |
|---|---:|---:|
| apple | 83 | 19 |
| banana | 77 | 25 |
| bell_pepper | 87 | 19 |
| carrot | 125 | 27 |
| cucumber | 92 | 20 |
| lemon | 80 | 20 |
| onion | 113 | 22 |
| orange | 85 | 24 |
| potato | 89 | 32 |
| tomato | 86 | 21 |

- **Groups:** 1,138 уникальных `group_id`; 8 multi-image групп размера 2 (G001, G003, G004, G005, G006, G007, G008, G009); G002 — singleton после QC; 1,130 singletons. G005 (2 изображения) целиком в validation; остальные multi-image группы целиком в train; group overlap = 0; все multi-image группы не разорваны.
- **Frozen manifests:** `data/manifests/train.csv` (917 × 30), `data/manifests/val.csv` (229 × 30), `data/manifests/split_info.json`. SHA-256: train `693c32d1b4f2571b2b9f891156fa26039aa02db153757eb96a23baf0535f156f`, val `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f`, split_info `74885f39a9d95f00e1f506d8847b3c549465ebe80adf8f8b3cbb87751e9743dc` (детерминизм подтверждён повторным запуском notebook 02).
- **29/29 integrity checks PASS:** unique candidate IDs; zero overlap; 1,146 total; exact manifest coverage; zero group overlap; all paths exist/decode; zero SHA-256 duplicates; **0 cross-split pHash pairs ≤8** (min cross-split pHash distance 10; 6 pairs на 10–12 визуально перепроверены — cross-class collisions или явно разные фото); test separation: нет совпадений по ID/path/SHA-256/pHash ≤8, min pHash distance к test set = 11; `SHA256SUMS` 201/201.
- **pHash note:** `phash_view` в `step2_final_manifest.csv` пуст для 188 Step 1c изображений и у 24 значений отличается на 1–2 бита от пересчитанного по текущим view-файлам; все проверки используют `phash_recomputed` (экспортирован в train/val); исходный manifest не изменялся.
- **Limitations split:** per-class val 19–32; source–class confounding сохраняется (bell_pepper val OI 63.2% vs pool 52.8%, +10.3 pp; potato 6.2% vs 11.6%); grouping покрывает pHash ≤8 и подтверждённые серии, не гарантирует отсутствие невыявляемых дубликатов.

### 5.2. Frozen phone test set (`data/test_phone/`)

- **Состав:** 200 фотографий, 10 классов × 20; 5 физических specimens на класс (`<class>_s1…s5`), каждый specimen снят при 4 условиях освещения (daylight, dim, flash, lamp). Фон и ракурс связаны с освещением по дизайну: `black ↔ 45deg`, `white ↔ close`, `wood ↔ side`, `tabletop ↔ top`; 50 фото на lighting/background/angle. Съёмка: iPhone 15 Pro Max; capture dates 2026-12-17…19.
- **Файлы:** санитизированные копии 1200×1600 JPEG q92 RGB, **без EXIF/GPS**; оригиналы HEIC 3024×4032 с метаданными хранятся приватно вне репозитория. В `manifest.csv` записаны `image_id, filename, class_name, class_id, specimen_id, lighting, background, camera_angle, collection_date, original_file_hash, original_filename, capture_datetime, sanitized_sha256, width, height`.
- **Lock:**
  - Freeze commit: `8a4e26329ac746583fa85641ecec1643b6148b10`
  - Git tag: `test-set-lock` (peeled commit совпадает)
  - Manifest SHA-256: `3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712`
  - `SHA256SUMS`: 200 изображений + manifest = 201 запись.
- **Правила:** после freeze нельзя добавлять/удалять/переименовывать/переразмечать/пережимать/предобрабатывать test images. Test set не используется для training/tuning/checkpoint selection/calibration/threshold selection. Финальная оценка — **один раз**, после фиксации всех решений.
- **Проверка 2026-12-20 `[VERIFIED]`:** `git diff --quiet test-set-lock -- data/test_phone` → identical; `shasum -a 256 -c SHA256SUMS` → 201 OK, 0 bad; `manifest.csv` hash совпадает.
- **Isolation audit:** в репозитории нет test-predictions/test-metrics/test-evaluation scripts; `predictions/`, `results/`, `weights/` пусты; notebook 01 использует test set только для валидации/целостности; notebook 02 — для leakage-хэшей и SHA256SUMS; notebook 03 явно исключает `test_phone` в проверках; notebook 04 проверяет, что входные пути не содержат `test_phone`, и пишет `phone_test_used=false`; `tests/test_training_pipeline.py` проверяет отсутствие test-путей в манифестах. Никаких следов evaluation на phone test не найдено. Ограничение аудита: репозиторные артефакты не могут доказать, что кто-то не открывал файлы вне репозитория вручную; по доступным данным phone test не оценивался.

---

## 6. Preprocessing

Заморожено в `src/data.py` (Stage 3); одинаково для E0 и E1; повторно не настраивалось.

- **Deterministic eval transform (validation/test):**
  1. `LetterboxResize(224)` — resize длинной стороны до 224 px (LANCZOS), затем center-pad до 224×224, fill `0` (без crop и без искажения пропорций).
  2. `ToTensor()`.
  3. ImageNet normalization: mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
- **Train augmentation (только train, on-the-fly, не настраивалась):**
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(degrees=15, interpolation=bilinear, fill=0)`
  - `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)`
  - порядок: letterbox → flip → rotation → jitter → ToTensor → Normalize.
- Raw files не изменяются; предобработанные копии не кэшируются.
- Проверено в notebook 02: shape `3×224×224`, eval deterministic, train stochastic, synthetic 300×600 → content 112×224.
- **CLIP:** `[PLAN]` для CLIP предполагается собственный официальный preprocessing (не ResNet-пайплайн); это должно быть зафиксировано в отдельном amendment до запуска CLIP.
- **Limitations:** чёрные поля letterbox (для 3:4 контент 168×224); rotation добавляет чёрные углы; hue jitter ±0.02 (~±7°) может слегка размывать цветовые различия lemon/orange; аугментация не тюнилась.

---

## 7. Model architectures

Исходный код: `src/models.py`; проверки — `tests/test_training_pipeline.py` (70/70 PASS `[VERIFIED]`).

### E0 — ScratchCNN (from scratch, random init)

- 4 convolutional blocks: `Conv2d(3×3, padding=1, bias=False) → BatchNorm2d → ReLU → MaxPool2d(2)`.
- Каналы: `3 → 32 → 64 → 128 → 256`; spatial: `224 → 112 → 56 → 28 → 14`.
- `AdaptiveAvgPool2d(1)` (Global Average Pooling) → `Flatten` → `Dropout(p=0.3)` → `Linear(256 → 10)`.
- **Параметров (trainable): 391,466.**
- Никаких pretrained weights.

### E1 — Fine-tuned ResNet-18

- `torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`.
- `model.fc = nn.Linear(512, 10)`.
- **Full fine-tuning:** все параметры `requires_grad=True` (11,181,642 trainable).
- Проверка: backbone weights равны pretrained ImageNet1K_V1 (`conv1.weight`), BatchNorm в training mode и trainable.

### E2 — CLIP Zero-Shot (planned exploratory; not implemented)

См. §13. В коде отсутствует.

---

## 8. Training configurations

### 8.1. Approved final configuration (`src/train.py::TRAINING_CONFIGS`, amendment 2026-12-20)

| Parameter | ScratchCNN | ResNet-18 |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | `1e-3` | `1e-4` |
| Betas | `(0.9, 0.999)` | `(0.9, 0.999)` |
| Eps | `1e-8` | `1e-8` |
| Weight decay | `1e-4` | `1e-4` |
| Batch size | 32 | 32 |
| Shuffle / drop_last | True / False | True / False |
| Loss | CrossEntropyLoss (без class weights/label smoothing) | CrossEntropyLoss |
| Epochs | 5 | 5 |
| Scheduler | CosineAnnealingLR | CosineAnnealingLR |
| T_max | 5 | 5 |
| eta_min | `1e-6` | `1e-6` |
| Precision / AMP | FP32 / disabled | FP32 / disabled |
| Early stopping | None | None |
| Seeds | `[0, 1, 2]` | `[0, 1, 2]` |
| Augmentation | `src/data.py::build_train_transform` | same |

- **Best checkpoint selection:** 1) highest validation Macro-F1; 2) tie → lower validation NLL; 3) tie → earlier epoch. (В `src/train.py`: `is_better_checkpoint`, `epochs_since_best`.)
- **Config hashes:**
  - ScratchCNN: `359bd07ba00255f51d685b41ea0c2c8533c9eb2338d790fd136f14d7ad99b177`
  - ResNet-18: `06750ebadb6c5b6de1291e1faf6a9bfb05364d9091b6c973c729164e9ec2e4c8`
  - Old (archived, 30 epochs): `d23da6c1396e07f761039b6f4deb073b4ce2d7ce7f29dee2441ed7de956f2010`
- **Dataset version:** `train-693c32d1_val-4582ace7` (SHA-256 префиксы train/val manifest).
- **Git commit, записанный в config.json всех 6 runs:** `03d217c49f54920b2a2bad7d009b1fc44fd1ec43`.

### 8.2. Pre-registration и amendment v1.1

- Pre-registration v1.0 добавлена в `docs/hypothesis_preregistration.md` **до любого обучения** (commit `2cc1f5f`).
- **Amendment 2026-12-20 (v1.1):** из-за жёсткого ограничения времени (~4 часа на 6 runs в Colab) бюджет эпох снижен с 30 (ScratchCNN) / 12 (ResNet-18) до **5/5**, `T_max` = 5 для обеих моделей. Остальные параметры, research question, H1–H4, estimands, метрики, bootstrap, decision rules, model selection rule, данные, split, preprocessing, архитектуры и single final test evaluation не изменены. На момент amendment один epoch старого ScratchCNN seed 0 успел завершиться; никакие validation/test метрики не отчитывались и не использовались для решений. Старые артефакты архивированы в `experiments/runs_archive/`; новый config hash; все runs перезапущены с epoch 1.
- Запись amendment — в начале `docs/hypothesis_preregistration.md` (Amendment log) и комментарии в `src/train.py`. **Не откатывать** к старым 30/12 эпохам.

### 8.3. Reproducibility / environment note

- `requirements.txt` в репозитории pinned на локальные версии (numpy 2.2.6, pandas 2.3.3, pillow 13.0.0, pillow-heif 1.9.0, scipy 1.16.3, scikit-learn 1.7.2, matplotlib 3.10.7, torch 2.14.0, torchvision 0.29.0).
- Фактическое окружение Colab-обучения отличалось: Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0, PIL 13.0.0, CUDA 13.0, Tesla T4 15.64 GB, NVIDIA driver 580.82.07. Эти версии зафиксированы в `config.json` (блок `environment`) и `experiments/experiment_log.csv`. `[OPEN]` — сто́ит явно задокументировать training environment в README/отчёте (и при необходимости добавить отдельный environment file), не меняя текущий `requirements.txt` без согласования.

---

## 9. Completed experiments

### 9.1. Six main training runs — COMPLETED (2026-12-20, Google Colab GPU)

| run_id | model | seed | status | completed epochs | best epoch | start UTC | finish UTC | total time (s) |
|---|---|---:|---|---:|---:|---|---|---:|
| `scratchcnn_seed0` | scratchcnn | 0 | completed | 5/5 | 5 | 12:06:44 | 12:34:03 | 1619.81 |
| `scratchcnn_seed1` | scratchcnn | 1 | completed | 5/5 | 5 | 12:34:04 | 12:53:15 | 1128.56 |
| `scratchcnn_seed2` | scratchcnn | 2 | completed | 5/5 | 5 | 12:53:16 | 13:12:26 | 1129.92 |
| `resnet18_seed0` | resnet18 | 0 | completed | 5/5 | 5 | 13:12:27 | 13:32:09 | 1150.24 |
| `resnet18_seed1` | resnet18 | 1 | completed | 5/5 | 4 | 13:32:10 | 13:51:52 | 1152.54 |
| `resnet18_seed2` | resnet18 | 2 | completed | 5/5 | 4 | 13:51:53 | 14:11:29 | 1145.41 |

- Суммарное время обучения ≈ **7,326 s ≈ 2 ч 02 мин**; `resume_count = 0`; `peak_gpu_memory_allocated` ≈ 895.96 MB (ResNet-18) / 1108.95 MB (ScratchCNN). `[VERIFIED]` по `run_status.json` и `experiment_log.csv`.
- `scratchcnn_seed0` первый epoch занял 726 s (включая старт/прогрев/архивацию); остальные ~223–234 s.
- **Hardware/software (Colab):** Tesla T4 15.64 GB, CUDA 13.0, NVIDIA driver 580.82.07; Python 3.13.18; torch 2.14.1+cu130; torchvision 0.29.1+cu130; numpy 2.4.6; pandas 2.2.3; scipy 1.16.3; scikit-learn 1.6.1; matplotlib 3.10.0; PIL 13.0.0; DataLoader `num_workers=2`; AMP off. `[REPORTED]` notebook 03 outputs + config.json.
- **Артефакты каждого run:** `config.json`, `history.csv`, `run_status.json`, `val_predictions.csv` (229 × 27), `best_model.pt`, `last_checkpoint.pt` (pt gitignored).
- **Experiment log:** `experiments/experiment_log.csv` — ровно 6 строк, все `completed`, с config_hash, best_epoch, метриками, временем, environment/hardware.
- **Training verification:** Sections 10–11 `notebooks/03_Training_Runs.ipynb` выполнены в Colab; вывод в локальной рабочей копии notebook: **«All 54 verification checks passed for completed runs.»** (9 checks × 6 runs: status, files, run id, config hash, history epochs, best epoch rule, best_model metadata, last_checkpoint, val_predictions). `[REPORTED]` + проверено чтением outputs.
- **Независимый read-only аудит предыдущего агента:** 20 проверок на run + 7 глобальных, 0 несоответствий; метрики пересчитаны из `val_predictions.csv` и совпали с `run_status.json`. `[REPORTED]`.
- **Технические тесты:** `python3 tests/test_training_pipeline.py` → **70/70 PASS** `[VERIFIED]` 2026-12-20 (после audit).
- **Архивированный старый run:** `experiments/runs_archive/scratchcnn_seed0__oldcfg-d23da6c1__20261220T120642Z/` — old config hash `d23da6c1…`, 30 epochs, 1 завершённый epoch, status `running`, не входит в активные результаты; `experiments/runs_archive/experiment_log_superseded.csv` содержит одну старую строку. **Не смешивать с новыми runs.**
- **Других экспериментов не было:** нет hyperparameter search, augmentation experiments, CLIP runs, calibration runs.

---

## 10. Training results (web validation only — NOT phone test)

Все значения ниже относятся **исключительно к web validation (229 изображений)**. Это не результаты phone test и не оценка domain shift. Метрики пересчитаны из `val_predictions.csv` в ходе аудита `[VERIFIED]` (кроме ECE — `[REPORTED]` Stage 6).

### 10.1. Per-seed results (best checkpoint по validation Macro-F1)

| run_id | best epoch | Val Macro-F1 | Val Accuracy | Val NLL | Val Brier |
|---|---:|---:|---:|---:|---:|
| `scratchcnn_seed0` | 5 | 0.633821 | 0.637555 | 1.110046 | 0.515560 |
| `scratchcnn_seed1` | 5 | 0.600319 | 0.611354 | 1.160898 | 0.539624 |
| `scratchcnn_seed2` | 5 | 0.647295 | 0.650655 | 1.133642 | 0.530559 |
| `resnet18_seed0` | 5 | 0.944243 | 0.943231 | 0.205859 | 0.095641 |
| `resnet18_seed1` | 4 | 0.942194 | 0.938865 | 0.205921 | 0.094651 |
| `resnet18_seed2` | 4 | 0.939190 | 0.938865 | 0.217898 | 0.098384 |

### 10.2. Mean ± sample SD (ddof=1) по трём seeds

| Metric | ScratchCNN | ResNet-18 |
|---|---:|---:|
| Macro-F1 | **0.6271 ± 0.0242** (0.627145 ± 0.024189) | **0.9419 ± 0.0025** (0.941876 ± 0.002541) |
| Accuracy | 0.6332 ± 0.0200 | 0.9403 ± 0.0025 |
| Macro Precision | 0.6446 ± 0.0162 | 0.9447 ± 0.0021 |
| Macro Recall | 0.6388 ± 0.0095 | 0.9409 ± 0.0039 |
| Weighted F1 | 0.6227 ± 0.0283 | 0.9403 ± 0.0023 |
| NLL | 1.1349 ± 0.0254 | 0.2099 ± 0.0069 |
| Multiclass Brier | 0.5286 ± 0.0122 | 0.0962 ± 0.0019 |
| ECE15 `[REPORTED]` | 0.1502 ± 0.0102 | 0.0574 ± 0.0043 |

- **Парная разница E1 − E0 по Macro-F1:** +0.3104 / +0.3419 / +0.2919 (seeds 0/1/2); mean **+0.3147 ± 0.0253**.
- **Training dynamics (history.csv):** ResNet-18 train Macro-F1 на epoch 5 ≈ 0.9978–0.9980 при val ≈ 0.94 (train–val gap 0.054–0.074); у seeds 1 и 2 validation Macro-F1 снизился на epoch 5 (best epoch 4). ScratchCNN улучшался до epoch 5 у всех seeds (best epoch 5), train Macro-F1 0.57–0.61 vs val 0.60–0.65 — признаков переобучения нет, скорее недообучение из-за бюджета 5 эпох. `[REPORTED]` Stage 6.

---

## 11. Stage 6 analysis (web validation only)

**Статус:** COMPLETED (2026-12-20). Использованы только шесть `val_predictions.csv` и `history.csv`; phone test не открывался; файлы не изменялись. Полный отчёт сохранён в **`docs/stage6_validation_analysis.md`** (перенесён туда дословно при handoff; содержит таблицы, confusion matrices, per-class анализ).

### 11.1. Ключевые результаты `[REPORTED]` (Macro-F1/Accuracy/NLL/Brier подтверждены `[VERIFIED]`)

| Metric | ScratchCNN | ResNet-18 |
|---|---:|---:|
| Macro-F1 | 0.6271 | 0.9419 |
| Accuracy | 0.6332 | 0.9403 |
| ECE15 | 0.1502 | 0.0574 |
| ECE10 / ECE20 | 0.1510 ± 0.0080 / 0.1581 ± 0.0074 | 0.0534 ± 0.0055 / 0.0567 ± 0.0047 |
| NLL | 1.1349 | 0.2099 |
| Brier | 0.5286 | 0.0962 |

### 11.2. Наблюдения

- **Performance:** ResNet-18 превосходит ScratchCNN на web validation во всех трёх seeds; разница по Macro-F1 +0.3147 ± 0.0253. Это различие двух полных конфигураций (архитектура + pretrained weights + оптимизация), а не изолированный эффект pretraining.
- **Variability:** ResNet-18 стабилен (Macro-F1 range 0.0051, SD 0.0025; seed agreement 93.9–97.8%); ScratchCNN вариативнее (range 0.0470, SD 0.0242; agreement 74.2–85.2%; максимальный разброс — potato F1 range 0.2598).
- **Per-class (F1, mean по seeds):**
  - ScratchCNN худшие: bell_pepper 0.4005, potato 0.4784, apple 0.5866; лучшие: tomato 0.7568, cucumber 0.7587, lemon 0.6775.
  - ResNet-18 худшие: onion 0.8836, potato 0.8941, cucumber 0.9093, orange 0.9243, bell_pepper 0.9259; лучшие: tomato 0.9922, apple 0.974, banana 0.979.
  - Наибольший прирост E1−E0: bell_pepper +0.5253, potato +0.4157, apple +0.3878.
- **Confusion (sum по 3 seeds):** общая проблемная пара — onion ↔ potato (ResNet: onion→potato 8, potato→onion 6; ScratchCNN potato→onion 30, onion→potato 10); у ScratchCNN также banana→lemon 17, potato→carrot 12, orange→carrot 10, apple→bell_pepper 9. ResNet-18: tomato и apple recall 100%, lemon 98.3%, carrot 95.1%.
- **Confidence:** обе модели в среднем underconfident на validation: mean confidence − accuracy = −0.0495 (ResNet-18), −0.1477 (ScratchCNN). Mean confidence 0.8908 ± 0.0075 (ResNet) vs 0.4854 ± 0.0119 (Scratch); correct vs incorrect mean confidence 0.9123 vs 0.5527 (ResNet), 0.5338 vs 0.4026 (Scratch). Ошибок: 13.7 ± 0.6 (ResNet), 84.0 ± 4.6 (Scratch).
- **High-confidence errors (≥0.90):** только ResNet-18: 1/0/2 по seeds 0/1/2; все — **onion → potato** (`commons_7313d7301968` seed0 conf 0.9107; `commons_364570d6bc01` seed2 conf 0.9203; `commons_7313d7301968` seed2 conf 0.9291). У ScratchCNN ошибок с confidence ≥0.90 нет (max 0.847).
- **Calibration:** ResNet-18 лучше откалиброван (ECE15 0.0574 vs 0.1502; NLL 0.2099 vs 1.1349), устойчиво к 10/15/20 bins. ECE на 229 объектах шумный; temperature scaling на Stage 6 **не применялся**.
- **Overfitting / budget:** ResNet-18 показывает train–val gap и снижение val F1 на epoch 5 у seeds 1,2; ScratchCNN не переобучен, но, вероятно, недоучен из-за 5-эпохового бюджета.
- **Limitations:** всё измерено на web validation (229, дисбаланс 19–32, source mix); seeds=3, без CI; checkpoint выбран по validation (selection optimism); ECE не proper scoring rule; причины ошибок — гипотезы для error analysis.
- **Что НЕ делалось:** никаких выводов о phone domain; domain drop, H1–H4, temperature scaling и selective prediction не выполнялись в Stage 6.

---

## 12. Current Stage 7 status — Calibration & Selective Prediction (validation only)

### 12.1. Статус

- **Implementation:** COMPLETED — первичная реализация 2026-12-20 (~15:12–15:21 UTC), затем архитектурный refactor (`src/calibration.py`, `tests/test_calibration.py`), scientific workflow optimization (753 → **348 Python LOC**, grouped audit 54 original + 3 integrity = 57) и follow-up (Selective Macro-F1; refined boundary optimum; documented frozen decisions path).
- **Execution на реальных validation predictions:** **NOT EXECUTED** `[VERIFIED]`.
- **Outputs:** отсутствуют: `experiments/calibration/` не существует; файлов `decisions.json`, `temperatures.json`, `thresholds.json`, `calibration_metrics.csv`, `selective_metrics.csv`, `reliability_data.csv`, `audit_report.json` нет ни в локальном repo, ни в Documents/Downloads `[VERIFIED]`.
- **Git:** notebook 04 **untracked**, commit/push не выполнялись.

### 12.2. Артефакт

- **Файл:** `notebooks/04_Calibration_and_Selective_Prediction.ipynb`
- 22 cells: 11 markdown + 11 code; **348 Python LOC**; `execution_count = null` у всех; outputs отсутствуют; nbformat 4.5 валиден; SHA-256 `d41a9223df1042cec318de4aadb75ca810e2892cca3841fe52ec36838a9e871a` `[VERIFIED]`.
- Реализация: reusable helpers в `src/calibration.py` (metrics/temperature/bootstrap/selective/AURC, reporting tables, plotting, artifacts/schema/serialization, grouped audit); synthetic tests в `tests/test_calibration.py` (318/318 PASS); notebook импортирует 34 имени из `src.calibration`.
- Секции: 0 Title/Scope/Hard rules; 1 Environment setup + 1b Drive/repo/paths; 2 Load and validate predictions; 3 Baseline calibration; 4 Temperature scaling; 5 Before vs after calibration; 6 Selective prediction; 7 Risk–coverage curves & AURC; 8 Frozen decisions; 9 Final verification.
- Выходные файлы (в Colab): `MyDrive/deep-learning-domain-shift/experiments/calibration/` — `decisions.json`, `temperatures.json`, `thresholds.json`, `calibration_metrics.csv`, `selective_metrics.csv`, `reliability_data.csv`, `audit_report.json`.

### 12.3. Реализованная методология (соответствует preregistration v1.1 + согласованным Stage 7 решениям)

- **Входы:** только `experiments/runs/<run_id>/val_predictions.csv` (6 файлов), `config.json`, `run_status.json`, `data/manifests/val.csv`. Phone test не читается; в Section 1 guard от существующего `decisions.json` (не перезаписывать).
- **Валидация входов (Section 2):** 229 строк, уникальные `candidate_id`, без NaN, порядок колонок, probability range и row-sum, `confidence = max(prob)`, `y_pred = argmax`, `softmax(logits) ≈ prob`, соответствие `val.csv`, config hash равен утверждённой 5-epoch конфигурации (`train.compute_config_hash`). При ошибке — stop.
- **Baseline calibration (Section 3):** NLL (natural log), multiclass Brier, ECE15 (primary) + ECE10/ECE20 (sensitivity), accuracy, Macro-F1; mean/median confidence, macro precision/recall/F1, weighted F1 остаются в `classification_metrics` и `calibration_metrics.csv`, но не показываются в основных таблицах; confidence histograms убраны из notebook (восстановимы по сохранённым probabilities); reliability diagrams объединены в Figure 1 (2 панели before vs after, все seeds). Binning convention: `edges = np.linspace(0, 1, B+1)`, bin index `searchsorted(edges, conf, side="right") − 1` с clip в `[0, B−1]` (значение на внутренней границе → upper bin; 1.0 → последний bin); пустые bins пропускаются.
- **Temperature scaling (Section 4):**
  - Primary вход — сохранённые `logits_0..9` (float64); проверка `softmax(logits) ≈ prob`.
  - Cross-check — `log(clip(prob, 1e-300, 1))` с row-centering; `fit_temperature` повторяется, относительное расхождение `T` ≤ 5% иначе AssertionError. В сохранённых данных min prob ≈ 1.4e-6…1.6e-5, нулевых вероятностей нет.
  - Модель: $p_T(y=c\mid x)=\mathrm{softmax}(z/T)_c$; одна scalar $T>0$ на (model, seed).
  - Оптимизация: L-BFGS-B по $\log T \in [\log 0.05, \log 50]$, старт $T=1$ ($\log T=0$), `ftol=1e-12`, `gtol=1e-8`, `maxiter=1000`; проверка по dense grid 10,000 log-spaced точек $T\in[0.01,100]$; при flat optimum у границы — fallback на точную границу (см. `fit_temperature`); сохраняются optimizer metadata, grid-best. **Boundary diagnostic:** `boundary_hit=True` только если T* достигает 0.05/50 в пределах численного tolerance `TEMPERATURE_TOL=1e-8` в log T (широкая полоса `abs(logT−log_bound)<0.01` удалена); strict interior значения рядом с границей остаются interior; optimizer bounds/objective/ftol/gtol/maxiter/dense-grid не изменялись.
  - Инвариант: argmax/accuracy/Macro-F1 до и после scaling обязаны совпадать точно (иначе AssertionError).
  - **H3a conditional paired bootstrap:** B=10,000, `default_rng(2026)`, paired indices (одни и те же validation-индексы before/after), $T^*$ fixed, percentile 2.5/97.5 linear; для ΔNLL и ΔECE. Везде явно помечено: **conditional fit-consistency analysis, NOT generalization CI**.
  - **Правила H3a (refined Option A):** `invalid temperature` только если T* non-finite или вне замкнутых bounds (с численным tolerance; вне `[0.05,50]`); `no evidence of miscalibration on validation` если $|T^*-1|\le 0.01$ или NLL improvement < 1e-4; `conditional fit-consistency check passed` если CI для ΔNLL целиком < 0; иначе `inconclusive (conditional CI includes 0)`. Boundary optimum (T* на 0.05/50 в пределах `TEMPERATURE_TOL=1e-8` в log T) получает diagnostic flag `boundary_hit`/`boundary_optimum` и оценивается тем же правилом; ECE: improved (upper CI < 0) / worsened (lower CI > 0) / no detectable change.
- **Before vs after (Section 5):** одна main table `Model × Metric` (`Before/After/Delta`, mean ± sample SD across seeds: NLL, ECE15, Multiclass Brier, ECE10/ECE20, Accuracy, Macro-F1) + Figure 1 reliability diagrams (2 панели ScratchCNN/ResNet-18, before dashed/open vs after solid/filled, все seeds, per-seed ECE15 аннотирован); per-run детали сохранены в `calibration_metrics.csv`, per-run H3a CI/решения — в `h3a_summary_table` (Section 4). Confidence histograms убраны; отдельные delta/summary таблицы удалены.
- **Selective prediction (Section 6):**
  - **Primary confidence:** uncalibrated $\max_c p(y=c\mid x)$ (`confidence` column, $T=1$).
  - **Threshold:** для каждого (model, seed) отдельно $\tau=\texttt{numpy.percentile}(s, 20, \texttt{method="linear"})$ (target validation coverage 80%); accept если $s\ge\tau$, ties accepted; фактический coverage записывается.
  - Метрики: coverage, selective accuracy, selective risk $=1-$SA, full-coverage accuracy, selective gain = SA − FA, **selective Macro-F1 (secondary; fixed labels 0..9, `zero_division=0`, NaN при пустом accepted set)**, accepted per class.
  - **Secondary sensitivity:** та же процедура для temperature-scaled confidence $s_T=\max\mathrm{softmax}(z/T^*)$; одна compact sensitivity table; primary threshold остаётся uncalibrated; primary и secondary таблицы включают колонку Selective Macro-F1.
- **Risk–coverage & AURC (Section 7):**
  - Threshold-based curves: для каждого уникального $t$ (descending) accept $s\ge t$ (ties не разрываются).
  - **AURC (secondary):** preregistered formula $\mathrm{AURC}=\frac{1}{N}\sum_{k=1}^{N}\mathrm{risk}@\mathrm{coverage}(k/N)$ с deterministic tie-break по порядку validation manifest (`np.lexsort` по −conf, затем index); плюс tie-aware step-curve sensitivity $\sum_j(c_j-c_{j-1})\mathrm{risk}_j$ по уникальным thresholds; одна компактная AURC table (per-run + model mean±SD) и Figure 2 risk–coverage (3 панели по seeds, обе модели, marker = τ operating point).
- **Frozen decisions (Section 8):** `build_stage7_artifacts` + `validate_stage7_schema` + `save_stage7_artifacts`; schema validation (6 runs, required fields, два confidence type, finite numeric values) и атомарная запись (tmp + `os.replace`, `allow_nan=False`) в canonical `CALIBRATION_DIR = MyDrive/deep-learning-domain-shift/experiments/calibration/` (path decision — §12.8): `decisions.json` (model, seed, temperature, baseline/calibrated NLL/Brier/ECE, `confidence_threshold_tau`, target/actual validation coverage, validation selective accuracy/risk, config_hash, validation_manifest_hash, protocol_version `hypothesis_preregistration_v1.1_2026-12-20`, timestamp UTC), `temperatures.json` (включая `boundary_hit`, optimizer/grid diagnostics), `thresholds.json` (включая `accepted_per_class`), `calibration_metrics.csv` (41 column, включая `boundary_hit`), `selective_metrics.csv` (12 rows × 17 columns; primary + secondary rows; включает `selective_macro_f1`; `accepted_per_class` — в `thresholds.json`), `reliability_data.csv`. Guard: повторная запись запрещена.
- **Final verification (Section 9):** `run_final_audit` — **57 checks = 54 original assertions (сохранены дословно, сгруппированы в 9 логических групп) + 3 final-audit-integrity checks (группа 10: все 54 original присутствуют/уникальны, SHA-256 шести файлов, phone_test_used=False/protocol)**: 6 runs; 229 predictions; нет NaN/Inf; T finite/positive/in bounds (обновлённое boundary-правило); saved T/τ match; argmax/accuracy/Macro-F1 invariant; τ = 20th percentile rule; coverage/selective metrics recompute; saved decision match tables; config hash; 6 output files exist; decisions not overwritten; input paths не содержат test_phone; protocol/manifest hash. `audit_report.json` пишется атомарно (`checks` с `group`/`origin`, 10-row `groups`, `files_sha256`, `n_original_checks=54`, `n_checks=57`, `environment`) и проверяется read-back. В notebook: compact 10-row group PASS/FAIL summary; детали — `audit_details(audit_result[, group])`; при FAIL — summary + failed details + `AssertionError`.

### 12.4. Что уже проверено локально

- Notebook 04: nbformat/compile OK; 22 cells (11 md + 11 code), **348 Python LOC**, 0 executed outputs (не запускался) `[VERIFIED]`. Synthetic tests: `python3 tests/test_calibration.py` → **318/318 PASS** (до boundary tests — 283/283; +35 boundary checks; 220 original baseline checks сохранены как первые 220 + 98 добавленных: optimization + Selective Macro-F1 + refined boundary; только in-memory synthetic arrays); `python3 tests/test_training_pipeline.py` → **70/70 PASS**; synthetic baseline-vs-optimized end-to-end dry-run: 7 output files, JSON identical except timestamps, CSV identical (`calibration_metrics.csv` 6×41, `selective_metrics.csv` 12×17, `reliability_data.csv` 135×11), 54/54 original audit checks identical, audit 57/57 PASS (10 groups); old-vs-new function equivalence — 0 расхождений на неизменённых полях/функциях, намеренные изменения boundary/selective_macro_f1 проверены отдельными synthetic tests; notebook imports 34 names from `src.calibration` — 0 missing; phone test/real validation predictions не использовались.
- В ходе аудита проверены входные данные, которые notebook 04 будет валидировать: колонки всех `val_predictions.csv` идентичны и совпадают с `EXPECTED_PREDICTION_COLUMNS`; `softmax(logits)` совпадает с `prob_*` до ~5e-8; `confidence = max(prob)`; `candidate_id`/`y_true` совпадают с `val.csv`; config hashes соответствуют утверждённой 5-epoch конфигурации.

### 12.5. Как запускать (вручную, Google Colab, CPU достаточно)

1. Убедиться, что на Google Drive есть `MyDrive/deep-learning-domain-shift/experiments/runs/` со всеми шестью run-директориями (`val_predictions.csv`, `config.json`, `run_status.json`).
2. Открыть notebook 04 в Colab: загрузить локальный файл (пока он не в GitHub) либо открыть из GitHub после commit/push (отдельное разрешение).
3. Запустить Sections 1–9 сверху вниз. Section 1b смонтирует Drive, склонирует/подтянет `main` (`git pull --ff-only`) и проверит пути/запись; если `experiments/calibration/decisions.json` уже существует — notebook остановится (защита frozen decisions).
4. Ожидаемо: `FINAL VERIFICATION: 57/57 checks passed (54 original + 3 final-audit-integrity); status=PASS`, 7 файлов в `MyDrive/deep-learning-domain-shift/experiments/calibration/`.
5. Скачать 7 файлов и положить локально в `experiments/calibration/` (структура как на Drive); затем — read-only аудит файлов (хеши, T*, τ, config hash, manifest hash, PASS-статус, воспроизводимость метрик из `val_predictions.csv`). **Не пересчитывать/не менять T* и τ.**
6. Не открывать phone test на этом этапе.

### 12.6. Результаты Stage 7

`[PLAN]` На момент handoff их **нет** (notebook не запускался). Никаких чисел temperature/threshold/calibration/selective в этом документе нет и выдумывать их нельзя.

### 12.7. Примечание: файлы, появившиеся во время handoff (20:51–20:52)

- **Историческое примечание (актуальное состояние — §0.5):** `src/calibration.py` и `tests/test_calibration.py` появились во время handoff, затем были доработаны в Stage 7 refactor/optimization/follow-up: notebook 04 импортирует `src.calibration`, `tests/test_calibration.py` содержит **318 synthetic checks** (`selective_macro_f1`, refined boundary rule, grouped audit, plots, artifacts).
- Текущая проверка: `python3 tests/test_calibration.py` → **318/318 PASS**; notebook 04 импортирует `src.calibration`; реальные `val_predictions.csv` и phone test не используются (только in-memory synthetic arrays).

### 12.8. Frozen decisions path — implementation decision (documented 2026-12-20)

- **Status:** documented implementation decision; consistent with the approved Stage 7 plan (user approval 2026-12-20, item 4) and with the current architecture. **Preregistration v1.1 itself is not edited here.**
- **Decision:** the canonical frozen-decisions path is **`experiments/calibration/decisions.json`**:
  - Google Colab / Drive: `MyDrive/deep-learning-domain-shift/experiments/calibration/decisions.json`;
  - local mirror after manual transfer: `experiments/calibration/decisions.json`.
  - **No duplicate file is written to `results/`.** `results/` remains reserved for later aggregate tables/figures/report artifacts.
- **Preregistration reference (text is legacy):** `docs/hypothesis_preregistration.md` v1.1 mentions `results/decisions.json` in §6 step 3, §9.4, §11.6 and §12. Those sentences fix the *role and content* of the frozen decisions (per-run \(T^*\), \(\tau\), validation metrics, checkpoint/config identifiers, hashes, protocol version, timestamp) before the single guarded phone-test evaluation; they do not change the methodology.
- **Architecture mapping:** in `notebooks/04_Calibration_and_Selective_Prediction.ipynb`, `EXPERIMENTS_DIR = Drive/MyDrive/deep-learning-domain-shift/experiments`, `CALIBRATION_DIR = EXPERIMENTS_DIR / "calibration"`, `DECISIONS_PATH = CALIBRATION_DIR / "decisions.json"`; `save_stage7_artifacts` writes the six artifacts there and refuses to overwrite an existing `decisions.json`; `run_final_audit` reads the saved files from this directory and records their SHA-256 in `audit_report.json`. The notebook markdown (§8), `docs/DEVELOPMENT_LOG.md` and this handoff reference the same path.
- **Rationale:** all Stage 7 outputs stay co-located in one Drive directory (and one local mirror), so there is a single source of truth for frozen decisions and no risk of divergence between `results/decisions.json` and `experiments/calibration/decisions.json`. The Stage 7 artifact layout approved by the user lists `experiments/calibration/` (not `results/`).
- **Alternatives considered:** (a) write `results/decisions.json` instead — rejected (inconsistent with Drive artifact layout and approved Stage 7 layout); (b) write both files — rejected (two frozen copies can diverge; unnecessary duplicate).
- **Impact on methodology:** none — location/path only; content fields, protocol version, timestamp, H1–H4 rules, temperatures and thresholds are unchanged; no duplicate decisions are created.
- **Follow-up for final evaluation:** the guarded phone-test evaluation must read frozen decisions from this canonical path (local `experiments/calibration/decisions.json`); if the course requires a `results/decisions.json` reference literally, record the mapping in a dated amendment/decision note rather than silently duplicating artifacts.

---

## 13. CLIP exploratory experiment plan (E2) — NOT STARTED

### 13.1. Статус `[PLAN]` / `[OPEN]`

- **Не начат:** кода, notebook, артефактов CLIP нет `[VERIFIED]`.
- **Критическое ограничение:** pre-registration v1.1 (и README) **явно исключают CLIP** («No other models; CLIP is excluded from the project», «Not in scope … CLIP»). Поэтому CLIP нельзя молча добавить в confirmatory analysis. Необходим отдельный **dated preregistration amendment** (с указанием даты, причины, затронутых секций и того, видел ли автор test results), оформленный **до любой оценки CLIP на phone test** и до запуска CLIP-notebook по согласованному порядку.
- E2 остаётся **exploratory**; H1–H4 и сравнение E0/E1 из-за CLIP не меняются.

### 13.2. Предварительная спецификация (из плана пользователя; требует фиксации в amendment)

- **Модель:** OpenAI CLIP ViT-B/32.
- **Режим:** zero-shot inference; никакого task-specific training/fine-tuning.
- **Prompt:** fixed template `"a photo of a {class}"`; для `bell_pepper` человекочитаемое `bell pepper`. Точные prompts фиксируются в `class_prompts.json`.
- **Preprocessing:** официальный CLIP preprocessing (не ResNet letterbox/ImageNet pipeline проекта); точная спецификация фиксируется в amendment/config.
- **Данные для оценки:** те же **229 web validation images** (тот же frozen `val.csv`).
- **Сохраняемые артефакты (предположительно; согласовать с фактической реализацией):** `experiments/clip/` — `config.json`, `class_prompts.json`, `predictions.csv`, `metrics.json`, `run_status.json`, `calibration_results.json`.
- **Не делать:** prompt tuning на phone test; любые решения по phone test до guarded evaluation; изменения E0/E1 training artifacts.

### 13.3. Предлагаемый порядок (после Stage 7)

1. Завершить Stage 7 для E0/E1 (запуск notebook 04, перенос outputs, аудит).
2. Подготовить formal dated preregistration amendment для CLIP (и явно решить, как это соотносится с `README.md`).
3. Зафиксировать точную модель, checkpoint, package version, preprocessing и prompts.
4. Создать `notebooks/05_CLIP_ZeroShot_Validation.ipynb`.
5. Запустить zero-shot inference на тех же 229 web validation images.
6. Сохранить predictions и validation metrics.
7. Зафиксировать все решения до phone-test evaluation.

`[OPEN]` Номер/имя notebook финальной оценки: в плане пользователя `05_CLIP_ZeroShot_Validation.ipynb`; в старом README `05_Statistical_Evaluation` — нужно согласовать нумерацию после Stage 7 (не создавать дубликаты; один канонический notebook на этап).

---

## 14. Final phone test evaluation plan (NOT STARTED)

### 14.1. Предусловия (все обязательны до единственной оценки)

1. E0/E1 training artifacts проверены (сделано: 54/54, 70/70 tests).
2. Stage 7 завершён (notebook 04 выполнен, outputs перенесены и проверены).
3. Temperature scaling decisions frozen (`T*` для каждой пары model–seed).
4. Selective prediction thresholds frozen (`τ` для каждой пары model–seed).
5. CLIP experiment завершён и его решения frozen (если CLIP включается; после amendment).
6. Preregistration amendments оформлены (включая v1.1, path decision, CLIP amendment).
7. Checkpoint IDs, config hashes, prompts и preprocessing зафиксированы.
8. Создан guarded evaluation pipeline (single guarded block/cell).

### 14.2. Seed policy `[OPEN]`

- Preregistration §9.2 фиксирует: каждая метрика отчётится **per seed** и **mean ± SD**; primary CI считается для **seed-averaged estimand** внутри bootstrap с одними и теми же resampled indices для всех seeds; seed-averaged quantities — unweighted mean трёх seeds.
- Пользователь требовал **заранее определить seed policy** для E0/E1 (per-seed evaluation или другой заранее обоснованный способ) и не придумывать его самостоятельно. Перед финальной оценкой нужно явно подтвердить политику (вероятно: оцениваются все три seed-matched checkpoint, отчёт per seed + seed-averaged; H2 primary verdict — по seed-averaged paired CI; seed heterogeneity — отдельно). Зафиксировать решение в amendment/decision note до запуска.

### 14.3. Что должна сделать финальная оценка

- Применить frozen модели/preprocessing/`T*`/`τ`/prompts (если CLIP) к **200 phone photos** (`data/test_phone/manifest.csv`, frozen). Единственная guarded evaluation; до запуска проверить целостность (`git diff --quiet test-set-lock -- data/test_phone`, `shasum -a 256 -c SHA256SUMS` → 201/201), а после — записать факт запуска и не изменять test set.
- Сохранить в `predictions/` (предсказания/logits/probabilities/labels, идентификаторы, seed/model/checkpoint/config hash) — **единственный источник правды для всех чисел**.
- Метрики/аналитика: overall & per-class metrics, raw и row-normalized confusion matrices, confidence outputs, calibration metrics before/after frozen `T*` (NLL, ECE15 + 10/20 sensitivity, Brier, reliability diagrams), selective metrics (coverage, selective accuracy/risk, gain, risk–coverage, AURC, per-class accepted counts, selective Macro-F1), provenance (checkpoint/config identifiers, evaluation timestamp, dataset manifest/hash, commit, environment).
- **H1–H4 по preregistration:**
  - H1: independent bootstrap (seed-averaged domain drop per model; resample val 229 и phone 200 независимо; B=10,000; seed 2026; percentile linear); secondary: per-seed drop CIs, last-epoch sensitivity, specimen-cluster bootstrap.
  - H2: paired bootstrap over 200 phone photos, same indices for both models и all seeds, seed-averaged Δ; primary verdict only from this rule; secondary: seed heterogeneity (per-seed Δ, sign agreement), accuracy difference CI, per-class F1 differences, specimen-cluster paired bootstrap.
  - H3a: уже на validation (Stage 7). H3b: phone-test transfer с frozen `T*` — paired bootstrap for ΔNLL/ΔECE/ΔBrier/accuracy, classification improved/worsened/no detectable change; per seed + mean ± SD.
  - H4: paired bootstrap over 200 phone photos с frozen τ; boundary convention: если $|A^{(b)}|=0$, SA=0; degeneracy rule: $B_0\ge1\%$ хотя бы у одного seed или observed coverage = 0 → not estimable/inconclusive at τ; отчёт coverage, SA, risk, selective gain, per-seed CI и $B_0$; secondary: temperature-scaled confidence, specimen-cluster bootstrap, risk–coverage/AURC.
- После финальной оценки: **никакой** донастройки моделей/температур/порогов/промптов; никаких повторных обращений к test для решений. Все дальнейшие таблицы/графики читают сохранённые predictions.
- Если integrity check не прошёл или произошёл случайный доступ к test — остановить оценку и записать инцидент до публикации результатов.

### 14.4. Пострезультатные (после единственной оценки)

- **Failure gallery ≥12 ошибок:** группировка по lighting / camera angle / background / look-alike classes / label error; для каждого примера: image, true, predicted, confidence, error category, short explanation; если причина неясна — гипотеза («hypothesis»), не выдумывать. Не использовать ошибки test для тюнинга.
- **Negative result ≥1:** только реально наблюдавшийся результат (H3b worsen/no improvement, H4 fail/coverage loss, H1/H2 contrary/inconclusive, и т.п.), с честным объяснением и ограничениями.
- **Report 1–2 страницы; slides ≤5; defense 8–10 минут.**
- **Reproducibility:** pinned requirements (и фактическое training environment), seeds, manifests/provenance, experiment log, saved predictions, weights (GitHub Release/accessible link + SHA-256) либо `weights/` если размер позволяет, evaluation scripts, **one-command/one-cell inference demo** на новом изображении (протестировать!), final README.

---

## 15. Repository structure

```text
deep-learning-domain-shift/
├── README.md                          # tracked; статус УСТАРЕЛ (см. §18/§20)
├── requirements.txt                   # tracked; локальные pinned версии (не Colab exact — §8.3)
├── .gitignore                         # tracked; игнорирует data/raw/, *.pt в experiments/runs
├── docs/
│   ├── hypothesis_preregistration.md  # tracked; v1.1 + amendment log — НЕ МЕНЯТЬ без approval
│   ├── PROJECT_HANDOFF.md             # НОВЫЙ, untracked (этот файл)
│   ├── DEVELOPMENT_LOG.md             # НОВЫЙ, untracked
│   └── stage6_validation_analysis.md  # НОВЫЙ, untracked (восстановленный Stage 6 report)
├── notebooks/
│   ├── 01_Data_Collection_and_EDA.ipynb                  # tracked; executed; Part A test-set validation
│   ├── 02_Preprocessing_and_Splitting.ipynb              # tracked; executed; split + preprocessing
│   ├── 03_Training_Runs.ipynb                            # tracked источник; рабочая копия с Colab outputs (uncommitted)
│   └── 04_Calibration_and_Selective_Prediction.ipynb     # UNTRACKED; 22 cells, 348 Python LOC; НЕ ЗАПУСКАЛСЯ
├── src/
│   ├── __init__.py
│   ├── config.py                      # classes, seeds, env detection, paths, device
│   ├── data.py                        # transforms, dataset checks, split helpers, integrity
│   ├── models.py                      # ScratchCNN, ResNet-18
│   ├── train.py                       # TRAINING_CONFIGS, training pipeline, checkpointing, verification
│   └── calibration.py                 # UNTRACKED; Stage 7 helpers; покрыт 318/318 synthetic tests; notebook 04 импортирует
├── tests/
│   ├── test_training_pipeline.py      # 70 checks; 70/70 PASS; synthetic data only; phone test не трогает
│   └── test_calibration.py            # UNTRACKED; 318/318 synthetic PASS
├── data/
│   ├── test_phone/                    # tracked, frozen: 200 JPEG + manifest.csv + SHA256SUMS (lock tag)
│   ├── manifests/                     # tracked: 15 файлов (audits, shortlist, logs, final manifest, train.csv, val.csv, split_info.json)
│   └── raw/                           # gitignored (~1.1 GB)
├── experiments/
│   ├── experiment_log.csv             # untracked; 6 completed runs
│   ├── runs/<run_id>/                 # untracked: 6 runs; config/history/status/val_predictions + .pt (gitignored)
│   ├── runs_archive/                  # untracked: old-config scratchcnn_seed0 (1 epoch) + superseded log; .pt NOT gitignored
│   └── calibration/                   # НЕ СУЩЕСТВУЕТ (появится после запуска notebook 04)
├── predictions/                       # пусто (planned)
├── results/                           # пусто (planned)
└── weights/                           # пусто (planned)
```

- В репозитории сейчас **отсутствуют** `configs/`, `report/`, `slides/` (появятся позже; README упоминает `report/report.pdf`, `slides/slides.pdf` в планируемой структуре).
- Canonical notebooks: 01, 02, 03, 04 — по одному на этап; не создавать локальные/Colab-копии в репозитории.

---

## 16. Artifact locations

| Путь | Содержимое | Git-статус | Примечания |
|---|---|---|---|
| `data/test_phone/` | 200 JPEG (10 классов), `manifest.csv`, `SHA256SUMS` | tracked, clean | read-only; lock tag `test-set-lock`; originals приватно вне repo |
| `data/manifests/train.csv`, `val.csv`, `split_info.json` | frozen split | tracked | SHA-256 §5.1 |
| `data/manifests/step2_final_manifest.csv`, `step2_rejected_audit.csv`, `step2_summary.json`, `source_audit_*.csv`, `step1_*`, `step2*_download_log_*.csv` | audit/provenance | tracked | не изменять |
| `data/raw/` | raw training images/crops (~1.1 GB) | gitignored | не коммитить |
| `experiments/experiment_log.csv` | 6 строк runs | untracked | не изменять вручную; только pipeline |
| `experiments/runs/<run_id>/` | `config.json`, `history.csv`, `run_status.json`, `val_predictions.csv`, `best_model.pt`, `last_checkpoint.pt` | untracked; `*.pt` gitignored | 6 runs; 531 MB (в осн. checkpoints) |
| `experiments/runs_archive/scratchcnn_seed0__oldcfg-d23da6c1__20261220T120642Z/` | old-config run (30 epochs, 1 epoch completed, status running) + `.pt` | untracked; `.pt` **НЕ** gitignored | только для истории; не смешивать |
| `experiments/runs_archive/experiment_log_superseded.csv` | старая строка лога | untracked | — |
| `experiments/calibration/` | 7 Stage 7 outputs | **отсутствует** | появится после Colab-запуска notebook 04; перенести с Drive вручную |
| `predictions/`, `results/`, `weights/` | пусто | tracked dirs (empty) | заполнятся на следующих этапах |
| `src/calibration.py`, `tests/test_calibration.py` | helper-функции Stage 7 (computations, reporting, plots, artifacts, grouped audit) + **318 synthetic checks** | untracked | 318/318 PASS; notebook 04 импортирует `src.calibration`; статус подтверждён |
| Google Drive `MyDrive/deep-learning-domain-shift/experiments/` | runs + (после запуска) calibration | внешнее хранилище | локально НЕ смонтирован; синхронизация вручную |
| `~/Documents/deep-learning-domain-shift-private/` | `PROJECT_STATE.md`, `DECISIONS.md`, `PROGRESS_LOG.md`, `DATASET_DOCUMENTATION.md`, `NEW_CHAT_HANDOFF.md` | вне репозитория, local-only | **устарели после Stage 3**; НЕ коммитить и не копировать в repo |
| Локальные session records предыдущих AI-агентов | отчёты Stage 4–7 | вне репозитория | Stage 6 report уже сохранён в `docs/stage6_validation_analysis.md`; Stage 7 — §12 |

---

## 17. Git workflow

### 17.1. Текущее состояние `[VERIFIED]` 2026-12-20

- Ветка: `main`; remote `origin` = `https://github.com/solnurs/deep-learning-domain-shift.git`.
- HEAD: `03d217c49f54920b2a2bad7d009b1fc44fd1ec43` — «Reduce epoch budget to 5 epochs for both models; archive stale-config runs»; `origin/main` на том же коммите.
- Tags: `test-set-lock` → peeled commit `8a4e26329ac746583fa85641ecec1643b6148b10`.
- Stash: пуст; dangling objects: нет.
- **Рабочее дерево НЕ чистое** (до создания docs в этом handoff):
  - `M notebooks/03_Training_Runs.ipynb` — только outputs/Colab metadata; исходный код ячеек идентичен HEAD (diff: 4957 insertions / 522 deletions — JSON outputs). SHA-256 рабочей версии `984bda92…`.
  - `?? experiments/` — untracked: `experiment_log.csv`, 6 × (`config.json`, `history.csv`, `run_status.json`, `val_predictions.csv`), `runs_archive/...` (включая 2 `.pt`, которые **не** покрыты `.gitignore`).
  - `?? notebooks/04_Calibration_and_Selective_Prediction.ipynb` — untracked, не запускался.
  - `?? src/calibration.py`, `?? tests/test_calibration.py` — появились во время handoff (20:51–20:52) от параллельного процесса; не входили в исходный срез аудита (§12.7).
  - После handoff: `?? docs/PROJECT_HANDOFF.md`, `?? docs/DEVELOPMENT_LOG.md`, `?? docs/stage6_validation_analysis.md`.

### 17.2. История коммитов (все 2026-12-20)

| Commit | Message |
|---|---|
| `48d0d29` | Set up minimal notebook-first project structure |
| `8a4e263` (tag `test-set-lock`) | Freeze phone test set: 200 sanitized photos, manifest and hashes |
| `8220011` | Record test-set freeze commit and manifest hash in README |
| `2e8bd9b` | Fix README status: test set is frozen and pushed |
| `f00560e` | Add Phase 2 source audit metadata (Commons and Open Images candidates) |
| `7ae9ee7` | Add Step 1 screening shortlist and summary (metadata only) |
| `083aa6f` | Step 1b: top up shortlist to >=100 accepted per class |
| `aca74f4` | Step 2: download originals, full-resolution QC, duplicates and leakage audit |
| `2875873` | Step 1c/2b: final limited top-up to >=100 accepted per class |
| `254c052` | Document notebook 01: objective, methodology, parameters, interpretation, conclusion |
| `2507a67` | Stage 3: group-aware train/validation split, integrity checks and preprocessing |
| `2cc1f5f` | Stage 4A/4B: pre-register hypotheses, add models, training pipeline, tests and Colab training notebook |
| `b4da94f` | Fix notebook 03 dependency check: use np/pd aliases |
| `03d217c` (HEAD) | Reduce epoch budget to 5 epochs for both models; archive stale-config runs |

### 17.3. Правила и риски Git

- **Commit/push — только после отдельного разрешения пользователя.** До коммита — `git status` и `git diff` review.
- Не коммитить: private docs, credentials, `.env`, raw data, большие checkpoints, `__pycache__`, `.DS_Store`, локальные абсолютные пути.
- **Внимание `.gitignore`:** игнорируется `experiments/runs/**/*.pt` и `*.pth`, но **не** `experiments/runs_archive/**/*.pt` (2 файла ~6.3 MB). При коммите Stage 7 artifacts не делать `git add -A`/`git add experiments` без явного решения; либо не коммитить archive, либо (с разрешения) добавить правило в `.gitignore` и закоммитить только config/history/status/superseded log.
- Ожидаемые (но НЕ выполненные) будущие коммиты: docs handoff; notebook 04; executed notebook 03 (outputs) + training artifacts (small files: configs, histories, statuses, `val_predictions.csv`, `experiment_log.csv`); после Stage 7 — `experiments/calibration/*` (7 файлов) и notebook 04 outputs (если будут сохранены в notebook); позже — predictions/results/report/slides/weights link. Решения о том, что коммитить, принимает пользователь.
- Один canonical notebook на этап; не перезаписывать более новую версию устаревшей копией; не делать destructive git-команды.
- Перед и после любых операций, касающихся test set, проверять:
  ```bash
  git diff --quiet test-set-lock -- data/test_phone && echo TEST_SET_OK
  (cd data/test_phone && shasum -a 256 -c SHA256SUMS | tail -1)   # 201 OK
  ```
- Colab-копия репозитория — `<repo>/` под `/content`; после ручного запуска notebook outputs остаются локально в Colab/на Drive; автоматического git push нет.

---

## 18. Existing documentation map

### 18.1. Документы в репозитории

| Документ | Статус | Назначение / проблемы |
|---|---|---|
| `docs/PROJECT_HANDOFF.md` (этот файл) | **актуален** (новый, untracked) | главный handoff; 22 раздела |
| `docs/DEVELOPMENT_LOG.md` | **актуален** (новый, untracked) | хронология; до этого dev log в repo не существовал; прошлые этапы реконструированы по git/артефактам/session records |
| `docs/stage6_validation_analysis.md` | **актуален** (новый, untracked) | полный Stage 6 report, восстановленный из session log |
| `docs/hypothesis_preregistration.md` | **актуален методологически** (v1.1) | H1–H4, estimands, bootstrap, decision rules, limitations; НЕ менять; есть расхождения с реализацией/планами — см. §18.3 |
| `README.md` | **УСТАРЕЛ частично** (см. §18.3) | данные/метки/lock/split описаны верно; статус, planned notebook order и заявление про CLIP устарели |
| `notebooks/01…04` markdown | актуальны | 01 — test-set validation; 02 — split/preprocessing; 03 — Colab training instructions; 04 — Stage 7 methodology (unexecuted) |
| `requirements.txt` | актуален для локальной среды; неполон для Colab/CLIP | pinned local core; фактическое training env — в config.json/experiment_log |

### 18.2. Локальные документы вне репозитория (НЕ коммитить)

| Документ | Статус | Примечание |
|---|---|---|
| `~/Documents/deep-learning-domain-shift-private/PROJECT_STATE.md` | **устарел** (после Stage 3) | не содержит Stage 4A/4B, training, Stage 6, Stage 7 |
| `.../DECISIONS.md` | **устарел** (D001–D026, после Stage 3) | решения Stage 4–7 там не записаны |
| `.../PROGRESS_LOG.md` | **устарел** (до Stage 3) | то же |
| `.../DATASET_DOCUMENTATION.md` | актуален по данным (Stage 3) | Stage 4+ не отражены |
| `.../NEW_CHAT_HANDOFF.md` | **устарел** (Stage 3) | заменён этим файлом как актуальный handoff |
| Session records предыдущих агентов | исторические | Stage 6 report извлечён в `docs/stage6_validation_analysis.md`; Stage 7 реализация — §12 + dev log |
| `/tmp/build_nb04.py`, `/tmp/test_nb04_synthetic.py` | временные (вне repo) | не коммитятся; могут исчезнуть |

### 18.3. Обнаруженные проблемы/противоречия (зафиксированы, НЕ исправлялись молча)

1. **README status stale:** строка «Model training has not started» неверна; planned notebook order (`03_Scratch_CNN → 04_ResNet18_FineTuning → 05_Statistical_Evaluation → 06_Calibration… → 07_Error_Analysis → 08_Final_Results`) не соответствует фактическим (01, 02, 03_Training_Runs, 04_Calibration_and_Selective_Prediction).
2. **CLIP scope conflict:** `docs/hypothesis_preregistration.md` (§1, §3) и `README.md` (строка 7) заявляют, что CLIP исключён/не входит в проект; текущий план — E2 CLIP zero-shot exploratory после dated amendment. Требуется amendment + согласованное обновление README.
3. **Путь frozen decisions — ЗАДОКУМЕНТИРОВАНО (2026-12-20):** preregistration §6 step 3, §9.4, §11.6, §12 упоминает `results/decisions.json`; утверждённый Stage 7 canonical implementation path — `experiments/calibration/decisions.json` (Drive: `MyDrive/deep-learning-domain-shift/experiments/calibration/decisions.json`; локальное зеркало: `experiments/calibration/decisions.json`). Implementation decision с rationale/architecture mapping задокументировано в §12.8; preregistration не редактировался, методология не меняется, дубликат в `results/` не создаётся.
4. **Selective Macro-F1 — ЗАКРЫТО (2026-12-20):** preregistration §7/§8.2 перечисляет selective macro-F1 как secondary metric. Добавлена функция `selective_macro_f1` (fixed labels `0..9`, `zero_division=0`, NaN при пустом accepted set) и поле `selective_macro_f1` в `selective_operating_point` → `selective_metrics.csv` (primary и secondary rows) и отображаемую таблицу; primary H4 metrics и decision rules не изменены. Synthetic tests добавлены.
5. **Boundary optimum classification — ЗАКРЫТО (2026-12-20):** принят уточнённый Option A: valid interior optimum — finite T* строго внутри `[0.05, 50]`; boundary optimum — T* достигает 0.05/50 в пределах только численного tolerance (`TEMPERATURE_TOL = 1e-8` in log T); широкая классификация `abs(logT−log_bound)<0.01` удалена; `boundary_hit` сохранён как diagnostic flag; boundary optimum оценивается тем же pre-registered H3a правилом; только non-finite/out-of-bounds T* → `invalid temperature`. Optimizer bounds/objective/ftol/gtol/maxiter/dense-grid verification не менялись; synthetic tests добавлены.
6. **Notebook 04 — Colab-only:** hard-coded `from google.colab import drive`, `/content/...`, Drive paths; не использует `src/config.py` environment detection (в отличие от требования master_prompt о едином environment-aware notebook). Приемлемо для запланированного ручного Colab-запуска, но это отклонение; notebook 03 также Colab-only by design.
7. **README layout** упоминает `report/report.pdf`, `slides/slides.pdf` — их ещё нет (ожидаемо, будущие deliverables).
8. **Требования к окружению:** `requirements.txt` (локальные версии) ≠ фактические версии Colab-обучения (см. §8.3); фактическое окружение записано в config.json/experiment_log, но не в README/report.
9. **`.gitignore` gap:** checkpoints в `experiments/runs_archive/` не игнорируются (см. §17.3).
10. **Отсутствует `STATUS.md`/`PROJECT_STATUS.md`** — статус вынесен в §0.1 этого документа; README Status не редактировался.
11. **`master_prompt.md`** (внешний файл, не в repo) предлагал другую нумерацию notebooks; официальный assignment и утверждённые этапные планы пользователя имеют приоритет. В repo не коммитить.
12. **Дублирование Stage 6 report** — ранее существовал только в session log; теперь сохранён в `docs/stage6_validation_analysis.md`; в handoff §11 — краткая сводка, полный текст в файле.
13. **Конкурентные/архитектурные изменения — ЗАКРЫТО (2026-12-20):** `src/calibration.py` и `tests/test_calibration.py` — намеренная модуляризация Stage 7; notebook 04 импортирует `src.calibration`, дублирование вычислений устранено; 318/318 synthetic tests PASS.

---

## 19. Important methodological decisions (не менять без approval)

1. **Research question** фиксирован дословно (§2).
2. **Две confirmatory модели:** E0 ScratchCNN (random init) и E1 fine-tuned ResNet-18 (ImageNet1K_V1, full fine-tuning); seeds 0,1,2; primary metric Macro-F1. Других моделей нет; CLIP — только exploratory после amendment.
3. **Fixed class mapping** 0–9 (apple … tomato); не переименовывать/не переупорядочивать.
4. **Источники данных:** только Open Images V7 (585) + Wikimedia Commons (561); итог 1,146; Fruits-360 и др. не использовались; расширение датасета остановлено.
5. **QC:** raw whole produce only; OI crop 4% margin, ≥224×224, no upscaling; title-conflict audit; two-stage visual QC; mixed-class reject; ambiguous reject.
6. **Дубликаты:** exact SHA-256 dedupe (canonical); pHash ≤8 → shared `group_id` (не удалять); 9–14 manual review; no author-only grouping; `group_id` сохраняется в split.
7. **Test set:** 200 фото, frozen before training (commit `8a4e263`, tag `test-set-lock`), read-only; никаких изменений; никакого tuning; оценивается **один раз** в конце; integrity проверяется по `SHA256SUMS` и git tag.
8. **Leakage prevention:** SHA-256 + pHash против test при сборе; 0 exact/≤8; split до моделирования; group-aware split; 29/29 checks; test set не участвует в split.
9. **Split:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, target `class_name`, groups `group_id`; fold 0 выбран по pre-declared rule; 917/229; frozen `train.csv`/`val.csv`/`split_info.json`.
10. **Preprocessing:** letterbox 224 + ImageNet norm для обеих моделей; train augmentation hflip 0.5, rotation ±15° (bilinear, fill 0), ColorJitter(0.2,0.2,0.2,0.02); eval deterministic; on-the-fly; не тюнилась.
11. **Pre-registration:** v1.0 до обучения (commit `2cc1f5f`); v1.1 amendment 2026-12-20 (5 epochs / T_max 5 для обеих моделей) до отчёта любых результатов; H1–H4 не изменены; старые run artifacts архивированы, config hashes изменены.
12. **Training configuration** фиксирована в `src/train.py::TRAINING_CONFIGS`; любое изменение — только новым config hash + approval; старые 30/12 epochs не возвращать.
13. **Checkpoint selection:** highest validation Macro-F1 → lower validation NLL → earlier epoch; checkpoint используется для всех validation-derived quantities и final test; selection optimism признаётся (H1) и покрывается last-epoch sensitivity.
14. **Validation usage:** validation используется для model selection, temperature fitting, threshold selection; это не независимый test; H3a CI — conditional fit-consistency (T* fixed), не generalization CI.
15. **Temperature scaling (H3):** per (model, seed), один scalar T; logits primary; log-prob cross-check; L-BFGS-B по log T ∈ [log 0.05, log 50], tol 1e-8, start T=1; dense grid 10,000 log-spaced [0.01, 100]; T* никогда не fit на phone test; argmax/accuracy/Macro-F1 инвариантны.
16. **Selective prediction (H4):** primary confidence = uncalibrated max softmax; τ = 20th percentile validation confidence (`numpy.percentile(..., 20, method="linear")`) per model–seed; accept `s ≥ τ`, ties accepted; secondary = temperature-scaled confidence (отдельно, не меняет primary threshold).
17. **AURC (secondary):** preregistered formula с deterministic tie-break по manifest order + tie-aware step-curve sensitivity; methods не смешивать.
18. **Bootstrap:** B=10,000; `BOOTSTRAP_SEED=2026` (`numpy.random.default_rng(2026)`); percentile 2.5/97.5 `method="linear"`; paired — same indices; H1 domain drop — independent resampling val/phone; H4 boundary convention + degeneracy rule; specimen-cluster bootstrap — secondary sensitivity (50 specimens × 4 photos).
19. **Frozen decisions path:** `experiments/calibration/decisions.json` (canonical; approved Stage 7; implementation decision documented in §12.8); legacy preregistration wording `results/decisions.json` — same role/content, no duplicate file; outputs не перезаписывать.
20. **Single final test evaluation:** только после фиксации всех решений; сохранить predictions/logits/probs; все отчёты — из saved predictions; после оценки ничего не менять/не переобучать; при нарушении integrity — стоп и инцидент.
21. **Honest reporting:** все гипотезы/ seeds / outcomes отчётить, включая inconclusive/contrary; ≥1 реальный negative result; никаких fabrications/HARKing; exploratory-анализы помечать.
22. **Public/private separation:** private docs и session records — вне repo, не коммитить; в публичные файлы не включать локальные пути с username; raw данные gitignored.

---

## 20. Known limitations and unresolved questions

### 20.1. Known limitations

- **Data:** 1,146 изображений (917/229); per-class validation 19–32; source–class confounding (apple/banana/tomato — OI only; lemon/onion — Commons only; bell_pepper/potato source-share deviations); OI crops vs Commons full images; возможны невыявляемые pHash дубликаты (same specimen в разных web-фото).
- **Training budget:** всего 5 эпох (time constraint); ScratchCNN вероятно недоучен; ResNet-18 имеет train–val gap (0.054–0.074) и снижение val F1 на epoch 5 у seeds 1,2; результаты не отражают полную сходимость.
- **Seeds:** 3 seeds — грубая оценка training variability; primary CIs покрывают только sampling uncertainty validation/test, не seed variability.
- **Validation reuse:** checkpoint selection, temperature fit и threshold selection используют одну и ту же validation (229) → validation metrics и domain drop оптимистично смещены; H3a CI conditional, не generalization; last-epoch sensitivity и specimen-cluster sensitivity — secondary.
- **Phone test design:** 200 фото = 10 классов × 5 specimens × 4 lighting; фото одного specimen коррелированы; background и angle связаны с lighting by design (black↔45deg, white↔close, wood↔side, tabletop↔top) → single-factor attribution невозможна; одна модель телефона, одна среда; photo-level bootstrap (assignment-mandated) скорее недооценивает uncertainty; specimen-cluster bootstrap — secondary.
- **Domain shift multi-factor:** web vs phone, framing, lighting, background, angle, device processing меняются вместе; drop — total effect.
- **Calibration:** ECE зависим от bins и sample size (229/200), не proper scoring rule (NLL/Brier рядом); global scalar T не исправляет class-conditional/input-dependent miscalibration и может менять ordering confidence; fit на web может не перенестись на phone.
- **Selective:** validation-chosen τ может не перенестись под shift; coverage может упасть; max-softmax может плохо ранжировать ошибки под shift; H4 может дать negative result.
- **Model comparison:** system-level (architecture + pretraining + optimization); нельзя изолировать эффект pretraining.
- **Bootstrap:** percentile approximation, no BCa; Monte Carlo error при 10k.
- **Generalisability:** только этот 10-классовый датасет, эти два web-источника, этот протокол съёмки.
- **Reproducibility:** `requirements.txt` pinned на локальные версии; фактическое Colab-окружение зафиксировано в config.json/experiment_log, но не в отдельном pinned-файле/report; Colab GPU (Tesla T4) недетерминирован по hardware; RNG seeds зафиксированы.
- **Audit limitation (phone test isolation):** по доступным репозиторным артефактам следов оценки phone test нет; невозможно доказать отсутствие ручного открытия файлов вне repo.

### 20.2. Unresolved questions / open items (требуют решения пользователя)

1. **Stage 7 execution:** notebook 04 не запускался; нужно выполнить в Colab (CPU), перенести 7 outputs в `experiments/calibration/`, провести read-only аудит. До этого Stage 7 не completed.
2. **Selective Macro-F1 — CLOSED (2026-12-20):** added as secondary metric in `selective_operating_point` / `selective_metrics.csv` / display table with synthetic tests; primary H4 metrics/decision rules unchanged. Per-class accepted counts already in `thresholds.json`.
3. **Path divergence `results/decisions.json` vs `experiments/calibration/decisions.json` — DOCUMENTED (2026-12-20):** implementation decision recorded in §12.8 (canonical `experiments/calibration/decisions.json`, no duplicate in `results/`, methodology unchanged; preregistration text not edited).
4. **Boundary optimum rule — CLOSED (2026-12-20):** refined Option A implemented (valid interior strictly inside [0.05, 50]; boundary optimum at 0.05/50 within numerical tolerance TEMPERATURE_TOL=1e-8 in log T; wide 0.01 log band removed; boundary diagnostic flag kept; same pre-registered decision rule; non-finite/out-of-bounds → invalid temperature); synthetic tests added.
5. **Final evaluation seed policy:** явно подтвердить перед guarded evaluation (preregistration §9.2: per seed + seed-averaged primary CI; не придумывать самостоятельно).
6. **CLIP amendment:** текст/дата/объём; как отразить в README и отчёте; точные prompts, checkpoint, package version, preprocessing; нумерация notebook 05 (CLIP vs final evaluation).
7. **Commit scope/approval:** notebook 03 outputs, notebook 04, `experiments/` artifacts, docs; `.gitignore` для archive `.pt`; не коммитить private/raw/checkpoints.
8. **README update:** актуализировать status, notebook order, CLIP scope statement (после решения по CLIP amendment) — не сделано намеренно.
9. **Weights упаковка:** GitHub Release / внешняя ссылка / `weights/`; SHA-256; размер и доступность для defense.
10. **One-cell inference demo:** где разместить (notebook 08/README), протестировать на новом изображении.
11. **Reproducibility environment:** как задокументировать фактические версии (README/report/requirements-colab?) без изменения `requirements.txt` без согласования.
12. **Private docs refresh:** обновить ли 5 локальных private-документов после Stage 4–7 (вне репозитория; не выполнено в этом handoff).
13. **Deadline/exam date:** не установлена в документах.
14. **Notebook 04 figures:** reliability diagrams показываются, но не сохраняются как PNG; для report понадобятся графики — регенерировать из `reliability_data.csv`/predictions или сохранить при запуске.
15. **`src/calibration.py` / `tests/test_calibration.py` — CLOSED (2026-12-20):** намеренная модуляризация Stage 7; notebook 04 импортирует `src.calibration`; 318/318 synthetic tests PASS; коммит — только после отдельного разрешения.

---

## 21. Detailed roadmap

> Каждый этап — с gate: остановка и approval пользователя перед следующим. Никаких commit/push без разрешения. Phone test не открывать до Stage 9 (guarded evaluation).

### Stage 7A — Review handoff и фиксация документации (СЕЙЧАС)
- Пользователь ревьюит `docs/PROJECT_HANDOFF.md`, `docs/DEVELOPMENT_LOG.md`, `docs/stage6_validation_analysis.md`.
- Решения по open items §20.2 (особенно selective macro-F1, path note, commit scope).
- При approve — commit docs (и, при желании, notebook 04 / notebook 03 outputs / small experiments artifacts) по отдельному разрешению; проверить `git status`/`git diff`; test-set lock не меняется.

### Stage 7B — (опционально, до запуска) минимальные правки notebook 04
- Только по решению пользователя: selective macro-F1, boundary wording, при необходимости environment-aware setup.
- Не менять методологию без approval; перепроверить nbformat и synthetic tests (`tests/test_calibration.py` — 318/318 PASS).

### Stage 7C — Execute notebook 04 in Colab (CPU)
- Условия: Drive содержит `experiments/runs/` (6 runs); `experiments/calibration/decisions.json` отсутствует.
- Run Sections 1–9; ожидаемо **57/57 PASS** (54 original + 3 final-audit-integrity), 7 files в `MyDrive/deep-learning-domain-shift/experiments/calibration/`.
- Сохранить/приложить console output; зафиксировать environment версии из audit_report.

### Stage 7D — Transfer & audit calibration outputs
- Скачать 7 файлов в локальный `experiments/calibration/`.
- Read-only аудит: наличие файлов, SHA-256 (сверить с `audit_report.json`), `T*` и `τ` (6 model–seed), config hash, validation manifest hash, PASS-статус, воспроизводимость метрик из `val_predictions.csv`; проверить, что `decisions.json` содержит все обязательные поля; не пересчитывать и не менять T*/τ.
- Зафиксировать: Stage 7 completed после аудита; температуры и пороги frozen (до phone test).
- Обновить docs (handoff status, dev log, при необходимости — amendment/decision note о путях).

### Stage 8 — CLIP E2 zero-shot (exploratory)
- Prereq: Stage 7 completed.
- Шаг 1: dated preregistration amendment (CLIP exploratory; model ViT-B/32, checkpoint, package version, official preprocessing, prompts, evaluation на 229 web val; CLIP не влияет на H1–H4; phone test не используется для prompt selection); согласовать с README scope statement.
- Шаг 2: `notebooks/05_CLIP_ZeroShot_Validation.ipynb`; зафиксировать точные prompt names (`bell pepper`), preprocessing, версии; zero-shot inference на 229 validation images (тот же `val.csv`).
- Шаг 3: сохранить `experiments/clip/` artifacts (config, prompts, predictions, metrics, status, calibration results — согласовать состав); провести аудит; заморозить решения до phone test.
- Не начинать без amendment и approval; не использовать phone test.

### Stage 9 — Freeze decisions & single guarded phone-test evaluation
- Собрать финальные frozen identifiers: 6 checkpoints (`experiments/runs/<run_id>/best_model.pt`), config hashes, validation manifest hash, 6 `T*`, 6 `τ`, CLIP config/prompts (если применимо), preprocessing, seed policy.
- Создать guarded evaluation notebook/cell (имя/номер согласовать; один canonical notebook): предварительные integrity checks (test lock, SHA256SUMS 201/201, decisions file hashes), затем единственный запуск на 200 phone photos; сохранить test predictions/logits/probs/labels в `predictions/`; посчитать метрики один раз; записать provenance/timestamp; read-back проверки; после запуска — запрет на изменения.
- Ожидаемые outputs: H1 independent bootstrap CIs domain drop (E0, E1; seed-averaged + per-seed + sensitivity); H2 paired bootstrap CI Δ (E1−E0; seed-averaged + per-seed + heterogeneity + sensitivity); H3b before/after T* (NLL/ECE/Brier, paired CIs, classification); H4 coverage, selective accuracy/risk/gain, CIs, $B_0$, degeneracy check, risk–coverage, AURC, selective macro-F1, per-class accepted counts; confusion matrices; calibration curves; all saved predictions.

### Stage 10 — Statistical evaluation reports & figures
- Все таблицы/графики из saved predictions; проверка воспроизводимости чисел; artifact hashes; при необходимости — отдельный notebook `06_Statistical_Evaluation` (название согласовать; не дублировать 05).
- Проверка всех preregistered verdicts (supported / contrary / inconclusive) без переформулировок.

### Stage 11 — Error analysis, failure gallery, negative result
- Failure gallery ≥12 ошибок на phone test, группировка по lighting / angle / background / look-alike / label error; image, true, predicted, confidence, category, explanation (или hypothesis); не тюнить модель по ошибкам.
- Negative result ≥1 из реально наблюдённого (H3b/H4/H1/H2 или др.); честные причины/ограничения.
- Анализ confidence/calibration/selective по классам и условиям (с учётом coupled design).

### Stage 12 — Reproducibility package
- Weights: положить/выложить 6 best checkpoints (Release/ссылка) + SHA-256; при необходимости `weights/README`.
- One-command/one-cell inference demo на новом изображении; протестировать.
- Pinned requirements + фактические версии (README/report); evaluation scripts; experiment log final; saved predictions; manifests/provenance; проверить воспроизводимость чисел инструктором.
- Финальный README: результаты, ссылки, команды, environment, limitations; обновить устаревшие разделы (после решений).

### Stage 13 — Report, slides, defense
- Report PDF 1–2 страницы (research question, methodology, dataset, architecture, loss, system design, experiments, results, CIs, error analysis, negative result).
- Slides ≤5; defense 8–10 минут (≈3 мин presentation + 5–7 мин discussion).
- Defense prep: объяснить весь pipeline, код, метрики, bootstrap, calibration, selective, domain shift; показать оригинальные фото/commit history test set; трассировка изображения raw → prediction; воспроизведение метрики из saved predictions.
- Submission via Teams до дедлайна (`[OPEN]` дата).

---

## 22. Exact next action

**Непосредственно после handoff (действие пользователя):** review этого документа и open items §20.2; разрешение на commit документации (и, при желании, других untracked файлов) — без разрешения commit/push не выполняются.

**Единственное следующее техническое действие проекта:** **выполнить Stage 7 — запустить `notebooks/04_Calibration_and_Selective_Prediction.ipynb` в Google Colab (CPU runtime) на шести сохранённых `val_predictions.csv`**, затем скачать 7 файлов из `MyDrive/deep-learning-domain-shift/experiments/calibration/` (`decisions.json`, `temperatures.json`, `thresholds.json`, `calibration_metrics.csv`, `selective_metrics.csv`, `reliability_data.csv`, `audit_report.json`) в локальный `experiments/calibration/` и провести read-only аудит.

Контрольные точки этого действия:
- Notebook 04 доступен в Colab (загрузить локальный файл или открыть из GitHub после отдельного commit/push); Drive содержит `experiments/runs/` с шестью run-директориями.
- `decisions.json` на Drive ещё не существует (иначе notebook остановится; не перезаписывать).
- Ожидаемый результат: `FINAL VERIFICATION: 57/57 checks passed (54 original + 3 final-audit-integrity); status=PASS`; 7 файлов; `phone_test_used=false`.
- После переноса: проверить hashes против `audit_report.json`, T*/τ, config hash, manifest hash; зафиксировать Stage 7 как completed только после фактического выполнения и аудита.
- Phone test set при этом **не открывается**.

---

*Конец документа `docs/PROJECT_HANDOFF.md` (v1.0, 2026-12-20).*
