# E2 — CLIP ViT-B/32 Exploratory Zero-Shot Protocol

**Document ID:** `clip_exploratory_protocol_v1.1_2026-12-21`
**Date created:** 2026-12-21 (v1.0); revised 2026-12-21 (v1.1, before any CLIP inference)
**Status:** fixed before any CLIP inference or CLIP evaluation result (no CLIP validation or phone-test result has been computed or seen at the time of writing)
**Revision note (v1.0 → v1.1, 2026-12-21, before any CLIP inference):** (a) the prompt list was replaced by 10 pre-defined grammatically correct prompts (one per class; canonical class IDs/ordering unchanged); (b) the NLL convention was changed from a fixed scale-100 factor to the pretrained CLIP model's own learned logit scale, `logits = cosine_similarity × exp(model.logit_scale)` (raw and exponentiated values recorded). No CLIP weights were loaded and no inference was run at either revision.
**Companion amendment:** [`docs/preregistration_amendment_clip_2026-12-21.md`](preregistration_amendment_clip_2026-12-21.md)
**Project:** DSSC5113 Deep Learning Final Project — *Can You Trust Your Model Outside the Lab?*

---

## 1. Purpose and status

This protocol defines **E2 — CLIP ViT-B/32 zero-shot classification**, an **exploratory** experiment added alongside the two already-completed supervised models (E0 ScratchCNN and E1 fine-tuned ResNet-18). The goal is to examine how a pretrained vision-language model classifies the same 10 classes **without any supervised fine-tuning**, as a third, qualitatively different learning paradigm (zero-shot vs from-scratch vs supervised transfer learning).

- E2 is **exploratory** and is **not** part of the confirmatory hypotheses H1–H4 of `docs/hypothesis_preregistration.md` v1.1.
- E2 **does not replace** E0 or E1 and does not change their architectures, training, checkpoints, predictions, calibration artifacts or reported results.
- The first (and, under this protocol, only) evaluation dataset is the **web validation split** `data/manifests/val.csv` (229 images).
- The frozen phone test set (`data/test_phone/`) is **not used** in any way: no prompt selection, no preprocessing selection, no threshold selection, no inference, no metric.
- Any change to this protocol after the first CLIP evaluation requires a new dated amendment; results must be reported as exploratory and separate from H1–H4.

## 2. Model identity and fixed implementation

- **Model:** CLIP ViT-B/32 (image encoder: ViT-B/32 with 32×32 patches and 224×224 input; text encoder: CLIP transformer; embedding dimension 512; text context length 77).
- **Weights:** pretrained **OpenAI CLIP ViT-B/32** weights, obtained from the Hugging Face Hub repository **`openai/clip-vit-base-patch32`** (the OpenAI CLIP ViT-B/32 checkpoint converted for the Transformers format). Only these weights may be used.
- **No supervised fine-tuning, no linear probing, no prompt learning/adapters, no model modification.** The model is used in `eval()` mode with frozen weights.
- **Implementation:** Hugging Face `transformers` (`CLIPModel`, `CLIPProcessor`) in the current local environment:
  - Python 3.12.9
  - `transformers==5.27.0`, `huggingface_hub==2.6.0`, `safetensors==0.8.0`
  - `torch==2.14.0`, `torchvision==0.29.0`
  - `numpy==2.2.6`, `pandas==2.3.3`, `pillow==13.0.0`, `scikit-learn==1.7.2`, `matplotlib==3.10.7`
- **Reproducibility of weights:** at implementation time the Hub **revision (commit hash)** actually resolved for `openai/clip-vit-base-patch32` and the **SHA-256 of the downloaded weight file(s)** must be recorded in `experiments/clip/config.json` and `experiments/clip/run_metadata.json`. No substitution of a different checkpoint or re-implementation is allowed. The exact installed package versions and device are also recorded at run time.
- **Device:** automatic selection `cuda` → `mps` → `cpu` (recorded); computation in float32; no AMP.
- **Random seed:** `2026` for Python `random`, NumPy and PyTorch (recorded). Inference is deterministic in `eval()` mode; reproducibility is verified by an internal second pass (§6).

## 3. Classes, ordering and fixed prompts

The canonical class IDs and names from `src/config.py` are preserved; class IDs are never reordered. Exactly **10 pre-defined grammatically correct prompts — one per class** — are fixed in advance:

| class_id | canonical `class_name` | exact prompt |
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

- **Exactly 10 prompts, one per class**, in **class_id order 0…9**; row `c` of the 10-row text-embedding matrix corresponds to class `c`. Canonical `class_name` values (`bell_pepper` keeps its underscore in the manifest/config mapping) and class ordering are unchanged; the class-name string for class 2 appears in its prompt as `bell pepper`.
- The prompt list is **frozen before any CLIP inference**. There is **no prompt ensembling**, **no prompt tuning**, no prompt engineering/fishing, no synonym/plural/punctuation variants, and **no further changes to the prompts after the evaluation begins**. Prompt choice must not depend on validation or phone-test results.
- **Prompt-list hash specification:** `prompt_list_sha256 = SHA-256(UTF-8("\n".join(prompts in class_id order 0…9)))` over the 10 exact prompt strings above (no trailing newline). This hash is recorded in `config.json` and `run_metadata.json`.

## 4. Preprocessing (official CLIP preprocessing only)

CLIP uses its **official preprocessing** via the `CLIPProcessor` / `CLIPImageProcessor` defaults for `openai/clip-vit-base-patch32`:

1. Convert image to **RGB**.
2. Resize the **shortest side to 224 px** using **bicubic** interpolation (`resample=3`).
3. **Center crop** to 224×224.
4. Rescale pixel values by **1/255**.
5. Normalize with CLIP mean `(0.48145466, 0.4578275, 0.40821073)` and std `(0.26862954, 0.26130258, 0.27577711)`.

- This is **not** the E0/E1 preprocessing: the project's letterbox + ImageNet normalisation transform (`src/data.py::build_eval_transform`) must **not** be applied to CLIP, and CLIP preprocessing must not be applied to E0/E1.
- No augmentation, no random resized crop, no test-time augmentation, no letterbox, no padding. Deterministic evaluation transform only.
- At implementation, the loaded processor's configuration values must be checked against the values above before inference; any mismatch stops the run and is reported.
- Images are the existing validation view images referenced by `data/manifests/val.csv` (`image_path` column, resolved relative to the repository root); they are opened read-only and never modified.

## 5. Evaluation dataset

- **Split:** the frozen web validation split only — `data/manifests/val.csv`, 229 images, split `validation`, SHA-256 `4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f`.
- Class counts (class_id 0…9): 19, 25, 19, 27, 20, 20, 22, 24, 32, 21.
- The training split is not used for CLIP by this protocol (zero-shot; no fitting of any kind). The phone test set is not used.
- The validation evaluation is performed once after protocol + amendment are fixed; no iterative tuning of prompts, preprocessing, scaling or metrics is permitted.

## 6. Inference procedure

1. **Text path:** tokenize the 10 fixed prompts with the official CLIP tokenizer (context length 77; standard padding/truncation for the 10 short prompts), pass through the CLIP text encoder, obtain 10 text embeddings, L2-normalize each embedding.
2. **Image path:** for each of the 229 validation images, load RGB, apply the official CLIP preprocessing (§4), pass through the CLIP image encoder, obtain one image embedding, L2-normalize it.
3. **Cosine similarity:** `S = E_image @ E_text.T`, shape `229 × 10`; entries are cosine similarities in `[-1, 1]` (not probabilities).
4. **Learned logit scale and logits:** before inference, read the pretrained model's learned scalar `model.logit_scale` (**raw value**) and compute its exponent (**exponentiated value**) `exp(model.logit_scale)`. Verify that the raw value is finite and that the exponentiated value is finite and strictly positive; record both values in `config.json`, `metrics.json` and `run_metadata.json`. Logits are formed as `logits[i, c] = S[i, c] × exp(model.logit_scale)`, using the pretrained scale as-is. The installed `transformers==5.27.0` `CLIPModel.forward` computes `logits_per_image = (image_embeds @ text_embeds.T) * self.logit_scale.exp()`; the implementation must verify that model-provided logits equal `S × exp(model.logit_scale)` within float tolerance (or compute the logits directly with this formula). **No temperature scaling, no calibration and no tuning of the logit scale on validation labels** is permitted.
5. **Prediction:** `y_pred = argmax_c S[i, c]` (deterministic; ties broken toward the lowest class_id, as in the project convention; the positive learned scale does not change the argmax).
6. **Saving:** for every validation image, save all ten similarity scores `sim_0 … sim_9` together with the true and predicted class IDs and identifiers (§8).
7. **Batching/settings:** fixed batch size 32, float32, `torch.no_grad()`, model in `eval()` mode, seed 2026.
8. **Reproducibility check:** inference over the validation set is performed twice under identical settings within the same run; `y_pred` must be identical and the maximum absolute difference between the two similarity matrices must be ≤ 1e-5. Only the first pass is saved; the check is recorded in `run_metadata.json`. If the check fails, the run stops and the issue is reported (no silent workaround).

No temperature scaling, calibration fitting, logit-scale tuning, selective-prediction threshold, prompt selection or other post-hoc adjustment is applied to CLIP in this protocol.

## 7. Fixed metrics (web validation only)

All metrics are computed from the saved validation prediction file (`experiments/clip/val_predictions.csv`, 229 rows), with the fixed label set 0…9 and `zero_division=0` where applicable:

- **Accuracy** = fraction of correct predictions.
- **Macro Precision**, **Macro Recall**, **Macro-F1** (unweighted mean over the 10 fixed classes).
- **Per-class Precision, Recall, F1** and support for classes 0…9.
- **Confusion matrix** 10×10 (raw counts; rows = true class, columns = predicted class; canonical class order).
- **NLL (exploratory metric; fixed convention using the pretrained CLIP model's own learned logit scale):** cosine similarities are converted to logits with the pretrained model's learned logit scale, `logits[i, c] = S[i, c] × exp(model.logit_scale)` — the same formula used by `transformers.CLIPModel.forward` (`logits_per_image = (image_embeds @ text_embeds.T) * self.logit_scale.exp()`, verified in `transformers==5.27.0`):
  - `p_c(i) = softmax(logits[i, :])_c`, `NLL = −(1/N) Σ_i ln p_{y_i}(i)` (natural logarithm; probability clipped at 1e-300 for numerical safety, matching the project convention).
  - Before inference, the raw `model.logit_scale` value and its exponentiated value `exp(model.logit_scale)` are read from the pretrained model, checked to be finite (with the exponentiated value strictly positive), and recorded in `config.json`, `metrics.json` and `run_metadata.json`. The scale is used exactly as learned during pretraining and is **not tuned on validation labels** or phone data; no temperature scaling or calibration is applied.
  - **These softmax outputs are not calibrated probabilities.** NLL is an **exploratory metric** defined by the pretrained learned logit scale; it must not be interpreted as a calibrated likelihood, and **CLIP NLL should not be directly interpreted as fully comparable to the supervised/calibrated E0/E1 NLL**. Any comparison with E0/E1 NLL must be explicitly qualified as exploratory and paradigm-non-equivalent.
- **Inference time:** wall-clock seconds for the complete zero-shot inference pass over all 229 validation images (preprocessing + image encoding + similarity computation), plus milliseconds per image; device and batch size recorded.
- **Model loading time:** wall-clock seconds to load the CLIP model and processor, reported separately from inference time (record whether weights came from a local cache or had to be downloaded).
- No ECE, Brier, calibration or selective-prediction metrics are defined for E2 in this protocol; likewise no confirmatory hypothesis tests, bootstrap CIs or decision thresholds are pre-registered for E2. E2 metrics are descriptive/exploratory only.

## 8. Output artifacts (`experiments/clip/`)

All E2 outputs live in a separate directory `experiments/clip/`, never mixed with `experiments/runs/` or `experiments/calibration/`:

- **`config.json`** — fixed configuration: protocol version/id, amendment reference, model identifier (`openai/clip-vit-base-patch32`), resolved Hub revision, weight file SHA-256, package versions, exact 10-prompt list (one prompt per class, class_id order) + prompt-list SHA-256 (specification §3), preprocessing parameters, class mapping (class_id → class_name → prompt), batch size, seed, device, validation manifest path + SHA-256, pretrained learned logit scale (raw `model.logit_scale` and `exp(model.logit_scale)`; no calibration/tuning), NLL convention (softmax over `cosine_similarity × exp(model.logit_scale)`, exploratory and not calibrated), evaluation split.
- **`val_predictions.csv`** — exactly 229 rows, one per validation image, columns: `candidate_id`, `y_true`, `y_pred`, `sim_0` … `sim_9`, `top1_similarity`, `top2_similarity`, `top1_minus_top2` (fixed order). No NaN/Inf; every image has all ten similarity scores.
- **`metrics.json`** — accuracy, macro precision/recall/F1, per-class precision/recall/F1/support, confusion matrix (10×10 raw counts), NLL under the documented pretrained-logit-scale convention together with the recorded raw and exponentiated `model.logit_scale` values, inference time (total, per-image mean), model loading time, n=229, class counts, and the explicit caveats that similarities/softmax(NLL) are not calibrated probabilities and that CLIP NLL is exploratory and not directly comparable to E0/E1 NLL.
- **`confusion_matrix.png`** — 10×10 confusion matrix figure with canonical class names (raw counts).
- **`run_metadata.json`** — timestamp (UTC), environment/package versions, device, resolved Hub revision and weight file SHA-256, raw `model.logit_scale` and `exp(model.logit_scale)` values, model loading time, inference time, reproducibility-check result (identical predictions; max similarity difference between passes), validation manifest SHA-256, row count, prompt-list SHA-256, git commit of the code used (if available), and confirmation that no phone-test path was accessed.

## 9. Pre-declared verification checks (before E2 can be called complete)

1. Exactly 10 classes; canonical class mapping/order 0…9 preserved; prompt strings match the table in §3 exactly.
2. Exactly 229 validation samples; unique `candidate_id`s matching `data/manifests/val.csv`; no duplicate records; no missing predictions.
3. No NaN or infinite similarity values; similarity shape 229×10; all ten scores saved per image.
4. `y_pred = argmax_c sim_c` for every row.
5. Preprocessing values equal the official CLIP processor defaults (§4); processor configuration recorded.
6. No phone-test path appears anywhere in inputs/outputs/config; no phone-test image is opened (only validation images from `val.csv`).
7. Reproducibility: second inference pass gives identical predictions and similarity scores within the 1e-5 tolerance.
8. Metrics recomputed from the saved `val_predictions.csv` equal `metrics.json`.
9. E0/E1 artifacts (`experiments/runs/`, `experiments/calibration/`, checkpoints, validation predictions) and `docs/hypothesis_preregistration.md` are unmodified.
10. The pretrained model's raw `model.logit_scale` and `exp(model.logit_scale)` are recorded, finite (exponentiated value strictly positive), and the logits equal `cosine_similarity × exp(model.logit_scale)`; if model-provided logits are used, they match this formula (tolerance check recorded).

## 10. Separation from confirmatory analysis and planned comparison

- E2 results are reported in a **separate exploratory section/table** and are never merged into the confirmatory results of H1–H4 or used to change them.
- After the validation evaluation, E2 may be compared descriptively with the existing E0/E1 **web-validation** results in a table (Model | Training paradigm | Validation Accuracy | Macro-F1 | NLL), using the existing E0/E1 validation results without recomputing or changing them: E0 ScratchCNN (from scratch), E1 ResNet-18 (supervised fine-tuning), E2 CLIP ViT-B/32 (zero-shot).
- The comparison must discuss the advantages of zero-shot learning, the effect of domain-specific supervised training, the different meaning of confidence/similarity (cosine similarity and the softmax over `cosine_similarity × exp(model.logit_scale)` NLL are not calibrated probabilities; CLIP NLL is exploratory and not directly comparable to E0/E1 NLL), and the limitations of comparing different model paradigms. No conclusions about the **phone domain** are drawn before a separate guarded phone-test evaluation.

## 11. Limitations recorded in advance

- A single fixed list of 10 pre-defined grammatically correct prompts (one per class) is used; prompt ensembling and prompt tuning are not performed and prompt sensitivity is not explored.
- Cosine similarities are not calibrated probabilities; NLL is an exploratory metric computed with the pretrained model's learned logit scale (`exp(model.logit_scale)`, recorded at inference), is not a calibrated likelihood and is not directly comparable to E0/E1 NLL; the logit scale is not tuned on validation labels.
- CLIP is evaluated zero-shot on web images without fine-tuning; domain-shift behaviour on phone photographs is untested and outside this protocol.
- Validation set size is 229 images with 19–32 images per class; metrics are descriptive/exploratory.
- Hub revision availability is outside the project's control; the resolved revision and weight SHA-256 are recorded to make the run traceable.

## 12. Status

Protocol fixed on 2026-12-21 **before any CLIP inference**. No CLIP model was loaded, no weights were downloaded, no validation predictions were generated and no phone-test data was accessed in preparing this protocol. Implementation (`notebooks/05_CLIP_Zero_Shot_Exploratory.ipynb`, outputs in `experiments/clip/`) and the validation evaluation await separate user approval.
