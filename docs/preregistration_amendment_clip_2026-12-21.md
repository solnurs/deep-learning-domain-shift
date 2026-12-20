# Preregistration Amendment — E2 CLIP ViT-B/32 Exploratory Zero-Shot Experiment

**Amendment ID:** `prereg_amendment_2026-12-21_clip_e2`
**Date created:** 2026-12-21 (v1.0); revised 2026-12-21 (v1.1, before any CLIP inference)
**Amends:** `docs/hypothesis_preregistration.md` version 1.1 (document dated 2026-12-20)
**Companion protocol:** [`docs/clip_exploratory_protocol.md`](clip_exploratory_protocol.md) (`clip_exploratory_protocol_v1.1_2026-12-21`)
**Revision note (v1.0 → v1.1, 2026-12-21, before any CLIP inference):** (a) the prompt definition was replaced by 10 pre-defined grammatically correct prompts (one per class; canonical class IDs/ordering unchanged); (b) the NLL convention was changed from a fixed scale-100 factor to the pretrained CLIP model's own learned logit scale, `logits = cosine_similarity × exp(model.logit_scale)` (raw and exponentiated values recorded at inference). No CLIP weights were loaded and no inference was run at either revision.
**Project:** DSSC5113 Deep Learning Final Project — *Can You Trust Your Model Outside the Lab?*

---

## 1. Purpose and reason

The original pre-registration v1.1 fixed the confirmatory scope to two supervised models, E0 ScratchCNN and E1 fine-tuned ResNet-18, and excluded CLIP. This dated amendment adds a **separate exploratory experiment, E2 — CLIP ViT-B/32 zero-shot**, to provide a third, qualitatively different learning paradigm (pretrained vision-language zero-shot classification) for descriptive comparison on the same 10 classes.

This amendment is created **before any CLIP inference or CLIP evaluation result**. No CLIP model has been run, no CLIP validation metric has been computed, and no phone-test data has been accessed. The original pre-registration v1.1 document is **not edited retroactively**; its text remains unchanged and this amendment is a separate dated record.

## 2. Amendments to the scope statements of v1.1

The following statements in v1.1 are amended **only to the extent necessary to permit the exploratory E2 experiment**:

- v1.1 §1 ("Models (fixed scope) … No other models; CLIP is excluded from the project") and §3 ("Not in scope … CLIP"): these continue to define the **confirmatory** scope exactly as before (E0 and E1 only); CLIP is permitted solely as the exploratory E2 experiment under this amendment.

Everything else in v1.1 — research question, class mapping, dataset, frozen train/validation split, E0/E1 architectures, training configuration, checkpoint selection, preprocessing for E0/E1, calibration/selective-prediction methodology, metrics definitions, bootstrap plan, decision rules, and the single guarded phone-test evaluation — remains unchanged.

## 3. Scope of E2 (exploratory only)

- **Model:** CLIP ViT-B/32 with pretrained **OpenAI CLIP weights** (`openai/clip-vit-base-patch32`), used zero-shot. **No supervised fine-tuning**, no linear probing, no prompt learning, no adapters, no modification of weights.
- **Exploratory status:** E2 is **not** part of the confirmatory hypotheses H1–H4, is not an additional confirmatory hypothesis, and has no pre-registered confirmatory decision rule. E2 results are descriptive and must be reported separately from confirmatory results.
- **No replacement:** E2 does not replace E0 or E1, and does not alter their training, checkpoints, validation predictions, calibration artifacts or reported numbers. E0/E1 confirmatory conclusions are computed exactly as before, without CLIP.
- **Prompts fixed in advance:** exactly **10 pre-defined grammatically correct prompts — one per class** — fixed in canonical class_id order 0…9 and listed in the protocol (§3): `a photo of an apple`, `a photo of a banana`, `a photo of a bell pepper`, `a photo of a carrot`, `a photo of a cucumber`, `a photo of a lemon`, `a photo of an onion`, `a photo of an orange`, `a photo of a potato`, `a photo of a tomato`. Canonical class IDs/names and ordering are unchanged (`bell_pepper` maps to the prompt string `bell pepper`). **No prompt ensembling, no prompt tuning, no prompt engineering/fishing, no synonym/plural variants, and no further changes to the prompts after the evaluation begins.** No prompt choice may depend on validation or phone-test results. Prompts were fixed before any CLIP inference; the prompt-list SHA-256 is computed over the 10 strings in class order (protocol §3).
- **Preprocessing fixed in advance:** the official CLIP preprocessing (RGB; resize shortest side 224 bicubic; center crop 224×224; rescale 1/255; CLIP mean/std), not the ImageNet/letterbox transform used by E0/E1. No augmentation or TTA.
- **First evaluation dataset:** Web Validation Data only — `data/manifests/val.csv`, 229 images — evaluated once after this amendment and protocol are fixed. Training images and the phone test set are not used for CLIP.
- **Metrics:** Accuracy, Macro Precision, Macro Recall, Macro-F1, per-class Precision/Recall/F1, 10×10 confusion matrix, NLL under the explicitly documented convention using the pretrained CLIP model's own learned logit scale — `logits = cosine_similarity × exp(model.logit_scale)` (raw `model.logit_scale` and `exp(model.logit_scale)` read from the pretrained model before inference, checked finite with exponentiated value strictly positive, and recorded in config/metadata), `p = softmax(logits)` — inference time and model loading time, as specified in the protocol. The NLL is an **exploratory metric**; **softmax outputs are not calibrated probabilities**; **CLIP NLL should not be directly interpreted as fully comparable to E0/E1 NLL**; no temperature scaling, calibration or tuning of the logit scale on validation labels is allowed. No ECE/Brier/calibration or selective-prediction metrics are defined for E2 in this amendment.
- **No phone test set:** no phone-test image is opened, no inference is run on it, and no prompt, preprocessing, scale or metric choice may be tuned using phone-test data. This amendment does **not** authorize a phone-test evaluation of CLIP; any such evaluation would require a new dated amendment and a separate guarded protocol before execution.
- **Reporting separation:** all E2 numbers are labelled exploratory and reported separately from the confirmatory H1–H4 results; comparison with existing E0/E1 web-validation results is descriptive only (different training paradigms and different meaning of confidence/similarity); no conclusions about the phone domain are drawn from web validation.

## 4. Fixed protocol details

The full fixed protocol (model identifier, weights source and traceability, the 10-prompt table, preprocessing parameters, inference procedure including L2-normalised embeddings, cosine similarities, the pretrained learned logit scale (`exp(model.logit_scale)`) and argmax, fixed metric definitions, artifact schema under `experiments/clip/`, pre-declared verification checks and limitations) is specified in `docs/clip_exploratory_protocol.md`, version `clip_exploratory_protocol_v1.1_2026-12-21`. It forms part of this amendment by reference. Prompts, preprocessing, metric definitions and the logit-scale/NLL convention are fixed there before any CLIP evaluation.

## 5. Test-set and result status at the time of amendment

- **Test results seen:** none for CLIP. No CLIP validation or phone-test evaluation result has been computed or seen.
- **Phone test set:** not used and not accessed; remains locked at tag `test-set-lock` (commit `8a4e26329ac746583fa85641ecec1643b6148b10`).
- **E0/E1 artifacts:** unchanged by this amendment.

## 6. Change control

Any later change to E2 (model/weights, prompt strings or class mapping, preprocessing, learned-logit-scale/NLL convention, metrics, evaluation split) or any proposal to evaluate CLIP on the phone test set requires a **new dated amendment** written before the corresponding evaluation. Results obtained under a later change are reported as exploratory and separate from H1–H4, and must not be presented as confirmatory.

## 7. Status

Amendment created 2026-12-21 (v1.0) and refined 2026-12-21 (v1.1: pre-defined grammatically correct 10-prompt list; pretrained learned logit scale for NLL), both before any CLIP inference. Implementation and validation evaluation of E2 await separate user approval.

---

*End of `docs/preregistration_amendment_clip_2026-12-21.md`.*
