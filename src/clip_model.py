"""E2 CLIP ViT-B/32 zero-shot helpers (exploratory, web validation only).

Implements ``docs/clip_exploratory_protocol.md`` v1.1 and
``docs/preregistration_amendment_clip_2026-12-21.md``.  Nothing in this module
reads or writes the phone test set; it operates only on the frozen web
validation manifest passed by the caller.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .config import CLASS_NAMES

# ---------------------------------------------------------------------------
# Frozen protocol constants (protocol v1.1)
# ---------------------------------------------------------------------------
MODEL_ID = "openai/clip-vit-base-patch32"
PROTOCOL_ID = "clip_exploratory_protocol_v1.1_2026-12-21"
AMENDMENT_ID = "prereg_amendment_2026-12-21_clip_e2"
FROZEN_PROMPTS: tuple[str, ...] = (
    "a photo of an apple",
    "a photo of a banana",
    "a photo of a bell pepper",
    "a photo of a carrot",
    "a photo of a cucumber",
    "a photo of a lemon",
    "a photo of an onion",
    "a photo of an orange",
    "a photo of a potato",
    "a photo of a tomato",
)
NUM_CLASSES = 10
FIXED_LABELS = list(range(NUM_CLASSES))
BATCH_SIZE = 32
SEED = 2026
REPRO_TOLERANCE = 1e-5
MODEL_LOGITS_ATOL = 1e-3
PROB_CLIP_EPS = 1e-300
VAL_MANIFEST_SHA256 = "4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f"

# Expected official CLIP preprocessing (protocol v1.1, section 4)
EXPECTED_IMAGE_PROCESSOR: dict[str, Any] = {
    "do_resize": True,
    "size": {"shortest_edge": 224},
    "resample": 3,  # PILImageResampling.BICUBIC
    "do_center_crop": True,
    "crop_size": {"height": 224, "width": 224},
    "do_rescale": True,
    "rescale_factor": 1.0 / 255.0,
    "do_normalize": True,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
    "do_convert_rgb": True,
}

SIM_COLUMNS = [f"sim_{c}" for c in range(NUM_CLASSES)]
LOGIT_COLUMNS = [f"logits_{c}" for c in range(NUM_CLASSES)]
# Protocol section 8 fixed order first; Stage 9.2 required extras appended.
PROTOCOL_PREDICTION_COLUMNS = [
    "candidate_id", "y_true", "y_pred", *SIM_COLUMNS,
    "top1_similarity", "top2_similarity", "top1_minus_top2",
]
EXTRA_PREDICTION_COLUMNS = ["image_path", "y_true_name", "y_pred_name", *LOGIT_COLUMNS]
PREDICTION_COLUMNS = PROTOCOL_PREDICTION_COLUMNS + EXTRA_PREDICTION_COLUMNS


# ---------------------------------------------------------------------------
# Hashing / identifiers
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """Streaming SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_list_sha256(prompts: Sequence[str] = FROZEN_PROMPTS) -> str:
    """Protocol v1.1 hash specification: SHA-256 over '\\n'.join(prompts in class order)."""
    payload = "\n".join(list(prompts)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_prompt_specification(prompts: Sequence[str] = FROZEN_PROMPTS) -> dict[str, Any]:
    """Check exactly 10 frozen prompts (one per class) in canonical class order."""
    prompts = list(prompts)
    issues: list[str] = []
    if len(prompts) != NUM_CLASSES:
        issues.append(f"expected {NUM_CLASSES} prompts, got {len(prompts)}")
    if len(set(prompts)) != len(prompts):
        issues.append("duplicate prompt strings")
    if prompts != list(FROZEN_PROMPTS):
        issues.append("prompt list differs from frozen protocol v1.1 list")
    if issues:
        raise ValueError("Prompt specification check failed: " + "; ".join(issues))
    return {
        "n_prompts": len(prompts),
        "one_per_class": True,
        "matches_protocol_v1_1": True,
        "prompt_list_sha256": prompt_list_sha256(prompts),
    }


def verify_class_names(class_names: Sequence[str] | None = None) -> list[str]:
    """Verify canonical class mapping/order 0..9 from src.config."""
    names = list(CLASS_NAMES if class_names is None else class_names)
    expected = ["apple", "banana", "bell_pepper", "carrot", "cucumber",
                "lemon", "onion", "orange", "potato", "tomato"]
    if names != expected or len(names) != NUM_CLASSES:
        raise ValueError(f"Canonical class mapping/order mismatch: {names!r}")
    return names


# ---------------------------------------------------------------------------
# Environment / model integrity
# ---------------------------------------------------------------------------
def seed_everything(seed: int = SEED) -> int:
    """Seed Python, NumPy and PyTorch (CUDA/MPS included where available)."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return int(seed)


def select_device() -> torch.device:
    """Protocol order: cuda -> mps -> cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collect_environment_versions() -> dict[str, str]:
    """Record runtime versions (no local paths)."""
    import importlib.metadata as md
    import platform
    import sys

    packages = [
        ("torch", "torch"), ("torchvision", "torchvision"),
        ("transformers", "transformers"), ("huggingface_hub", "huggingface_hub"),
        ("safetensors", "safetensors"), ("numpy", "numpy"), ("pandas", "pandas"),
        ("pillow", "pillow"), ("scikit-learn", "scikit-learn"),
        ("matplotlib", "matplotlib"),
    ]
    out: dict[str, str] = {"python": sys.version.split()[0], "platform": platform.platform()}
    for key, dist in packages:
        try:
            out[key] = md.version(dist)
        except md.PackageNotFoundError:
            out[key] = "not installed"
    return out


def git_commit(project_root: str | Path) -> str | None:
    """Return current git commit hash if available (read-only), else None."""
    try:
        res = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return res.stdout.strip() or None
    except Exception:
        return None


def _norm_json_value(value: Any) -> Any:
    """Convert tuples / PIL enums / numpy scalars to JSON-friendly values."""
    if isinstance(value, dict):
        return {str(k): _norm_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_norm_json_value(v) for v in value]
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        return _norm_json_value(value.value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _values_close(a: Any, b: Any, atol: float = 1e-9) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_values_close(a[k], b[k], atol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_values_close(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= atol
    return a == b


def verify_image_processor(image_processor: Any) -> dict[str, Any]:
    """Verify the loaded CLIP image processor matches protocol section 4 exactly."""
    record = _norm_json_value(image_processor.to_dict())
    issues: list[str] = []
    for key, expected in EXPECTED_IMAGE_PROCESSOR.items():
        actual = record.get(key)
        if not _values_close(actual, expected, atol=1e-12):
            issues.append(f"{key}: expected {expected!r}, got {actual!r}")
    if issues:
        raise ValueError("CLIP preprocessing does not match protocol: " + "; ".join(issues))
    return {k: record[k] for k in EXPECTED_IMAGE_PROCESSOR}


def resolve_model_revision(model_id: str = MODEL_ID) -> dict[str, Any]:
    """Resolve the Hugging Face Hub revision and weight file names (no guessing)."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(model_id)
    revision = getattr(info, "sha", None)
    siblings = [s.rfilename for s in info.siblings]
    weight_files = [
        f for f in siblings
        if f.endswith((".bin", ".safetensors", ".pt", ".pth"))
    ]
    if not isinstance(revision, str) or len(revision) != 40:
        raise RuntimeError(f"Could not resolve a reliable Hub revision for {model_id}: {revision!r}")
    if not weight_files:
        raise RuntimeError(f"No weight files found for {model_id}: {siblings!r}")
    return {"model_id": model_id, "revision": revision, "siblings": siblings,
            "weight_files": sorted(weight_files)}


def load_clip_model_and_processor(
    revision: str,
    weight_files: Sequence[str],
    model_id: str = MODEL_ID,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load the cached/pinned CLIP model + processor, record revision/weight hashes/timings."""
    from huggingface_hub import try_to_load_from_cache
    from transformers import CLIPModel, CLIPProcessor

    cached_before = {
        fn: isinstance(try_to_load_from_cache(model_id, fn, revision=revision), str)
        for fn in weight_files
    }
    t0 = time.perf_counter()
    model = CLIPModel.from_pretrained(model_id, revision=revision)
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)
    if device is not None:
        model = model.to(device)
    model.eval()
    loading_time = float(time.perf_counter() - t0)

    # Locate the exact cached snapshot files for the pinned revision and hash them.
    snapshot_dir: Path | None = None
    weight_records: dict[str, dict[str, Any]] = {}
    for fn in weight_files:
        cached = try_to_load_from_cache(model_id, fn, revision=revision)
        if not isinstance(cached, str) or not Path(cached).is_file():
            raise RuntimeError(f"Pinned weight file is not available locally after loading: {fn}")
        fp = Path(cached)
        if snapshot_dir is None:
            snapshot_dir = fp.parent
        elif fp.parent != snapshot_dir:
            raise RuntimeError("Weight files do not share one snapshot directory")
        weight_records[fn] = {"sha256": sha256_file(fp), "size_bytes": int(fp.stat().st_size)}
    if not weight_records or snapshot_dir is None:
        raise RuntimeError("No weight file hashes could be computed")
    if snapshot_dir.name != revision:
        raise RuntimeError(
            f"Resolved snapshot directory does not match pinned revision: {snapshot_dir.name} != {revision}"
        )

    # Record hashes of the small config/processor files for traceability.
    aux_hashes: dict[str, str] = {}
    for fn in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        cached = try_to_load_from_cache(model_id, fn, revision=revision)
        if isinstance(cached, str) and Path(cached).is_file():
            aux_hashes[fn] = sha256_file(cached)

    from_weights_source = (
        "local_cache" if all(cached_before.values()) else
        ("partially_cached" if any(cached_before.values()) else "downloaded_from_hub")
    )
    return {
        "model": model,
        "processor": processor,
        "model_loading_time_sec": loading_time,
        "revision": revision,
        "weight_files_sha256": weight_records,
        "auxiliary_file_sha256": aux_hashes,
        "weights_present_in_cache_before_load": cached_before,
        "weights_source": from_weights_source,
    }


def get_logit_scale(model: torch.nn.Module) -> dict[str, Any]:
    """Read raw model.logit_scale and exp(...), with finite/positive checks."""
    param = getattr(model, "logit_scale", None)
    if param is None:
        raise RuntimeError("Model has no logit_scale parameter")
    raw_t = param.detach().cpu().to(torch.float64).reshape(-1)
    if raw_t.numel() != 1:
        raise RuntimeError(f"Expected scalar logit_scale, got shape {tuple(param.shape)}")
    raw = float(raw_t.item())
    exp_val = float(np.exp(raw))
    raw_finite = bool(np.isfinite(raw))
    exp_finite = bool(np.isfinite(exp_val))
    exp_positive = bool(exp_val > 0.0)
    if not (raw_finite and exp_finite and exp_positive):
        raise ValueError(
            f"Invalid logit scale: raw={raw!r} finite={raw_finite}, "
            f"exp={exp_val!r} finite={exp_finite}, positive={exp_positive}"
        )
    return {
        "source": "pretrained model.logit_scale",
        "raw": raw,
        "exp": exp_val,
        "raw_finite": raw_finite,
        "exp_finite": exp_finite,
        "exp_positive": exp_positive,
    }


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def load_rgb_images(image_paths: Sequence[str | Path]) -> list[Image.Image]:
    """Open images read-only as RGB (same convention as the project dataset)."""
    images: list[Image.Image] = []
    for p in image_paths:
        with Image.open(p) as img:
            images.append(img.convert("RGB"))
    return images


def _extract_projected_features(output: Any) -> torch.Tensor:
    """Extract projected embeddings from transformers CLIP feature outputs.

    ``transformers==5.27.0`` returns a ``BaseModelOutputWithPooling`` whose
    ``pooler_output`` is the projected text/image embedding (512-d).  Tensors
    or tuples are accepted for robustness across versions.
    """
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise RuntimeError(f"Unsupported CLIP feature output type: {type(output)!r}")


def encode_text_features(model: Any, processor: Any, prompts: Sequence[str],
                         device: torch.device) -> torch.Tensor:
    """Return L2-normalized CLIP text embeddings (10 x 512, float32, CPU)."""
    text_inputs = processor(
        text=list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=77
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
    with torch.no_grad():
        feats = model.get_text_features(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs.get("attention_mask"),
        )
    feats = _extract_projected_features(feats)
    feats = F.normalize(feats.float(), p=2, dim=-1)
    return feats.detach().cpu()


def encode_image_features(model: Any, processor: Any, image_paths: Sequence[str | Path],
                          device: torch.device, batch_size: int = BATCH_SIZE) -> torch.Tensor:
    """Return L2-normalized CLIP image embeddings (N x 512, float32, CPU)."""
    parts: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(image_paths), int(batch_size)):
            batch_paths = image_paths[start:start + int(batch_size)]
            images = load_rgb_images(batch_paths)
            pixel_values = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            feats = model.get_image_features(pixel_values=pixel_values)
            feats = _extract_projected_features(feats)
            feats = F.normalize(feats.float(), p=2, dim=-1)
            parts.append(feats.detach().cpu())
    return torch.cat(parts, dim=0) if parts else torch.empty((0, 512))


def run_zero_shot_pass(model: Any, processor: Any, prompts: Sequence[str],
                       image_paths: Sequence[str | Path], device: torch.device,
                       batch_size: int = BATCH_SIZE) -> dict[str, Any]:
    """One complete zero-shot pass over the validation images.

    Time includes text encoding, image preprocessing, image encoding and the
    similarity product (protocol section 7 'Inference time').
    """
    model.eval()
    t0 = time.perf_counter()
    text_feats = encode_text_features(model, processor, prompts, device)
    image_feats = encode_image_features(model, processor, image_paths, device, batch_size)
    if image_feats.shape[0] != len(image_paths):
        raise RuntimeError(f"Expected {len(image_paths)} image embeddings, got {image_feats.shape[0]}")
    sims = (image_feats.to(torch.float64) @ text_feats.to(torch.float64).T).numpy()
    y_pred = np.argmax(sims, axis=1).astype(int)
    elapsed = float(time.perf_counter() - t0)
    return {
        "similarity": sims,
        "y_pred": y_pred,
        "inference_time_sec": elapsed,
        "n_images": int(len(image_paths)),
        "batch_size": int(batch_size),
        "image_embedding_shape": list(image_feats.shape),
        "text_embedding_shape": list(text_feats.shape),
    }


def verify_model_logits_formula(model: Any, processor: Any, prompts: Sequence[str],
                                image_paths: Sequence[str | Path], similarity_batch: np.ndarray,
                                exp_logit_scale: float, device: torch.device,
                                atol: float = MODEL_LOGITS_ATOL) -> dict[str, Any]:
    """Compare model-provided logits_per_image with similarity * exp(logit_scale)."""
    model.eval()
    text_inputs = processor(
        text=list(prompts), return_tensors="pt", padding=True, truncation=True, max_length=77
    )
    images = load_rgb_images(image_paths)
    image_inputs = processor(images=images, return_tensors="pt")["pixel_values"]
    inputs = {
        "input_ids": text_inputs["input_ids"].to(device),
        "attention_mask": text_inputs["attention_mask"].to(device),
        "pixel_values": image_inputs.to(device),
    }
    with torch.no_grad():
        outputs = model(**inputs)
    model_logits = outputs.logits_per_image.detach().float().cpu().double().numpy()
    expected = np.asarray(similarity_batch, dtype=np.float64) * float(exp_logit_scale)
    if model_logits.shape != expected.shape:
        raise RuntimeError(f"Logits shape mismatch: {model_logits.shape} vs {expected.shape}")
    max_abs_diff = float(np.max(np.abs(model_logits - expected)))
    return {
        "n_images_checked": int(model_logits.shape[0]),
        "max_abs_diff_vs_model_logits": max_abs_diff,
        "tolerance": float(atol),
        "passed": bool(max_abs_diff <= float(atol)),
    }


# ---------------------------------------------------------------------------
# Metrics / predictions
# ---------------------------------------------------------------------------
def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable softmax in float64."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def compute_clip_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    similarity: np.ndarray,
    logits: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Fixed protocol v1.1 metrics (no calibration/Brier/ECE for E2)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    logits = np.asarray(logits, dtype=np.float64)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=FIXED_LABELS, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=FIXED_LABELS)
    probs = softmax_np(logits)
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], PROB_CLIP_EPS, None)
    nll = float(-np.mean(np.log(p_true)))
    per_class = [
        {
            "class_id": int(c),
            "class_name": class_names[c],
            "precision": float(precision[c]),
            "recall": float(recall[c]),
            "f1": float(f1[c]),
            "support": int(support[c]),
        }
        for c in FIXED_LABELS
    ]
    counts = {class_names[c]: int(np.sum(y_true == c)) for c in FIXED_LABELS}
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "class_counts": counts,
        "nll": nll,
    }


def build_predictions_frame(
    val_df: pd.DataFrame,
    image_paths_rel: Sequence[str],
    similarity: np.ndarray,
    logits: np.ndarray,
    y_pred: Sequence[int],
    class_names: Sequence[str] = CLASS_NAMES,
) -> pd.DataFrame:
    """Assemble val_predictions.csv with protocol fixed columns + required extras."""
    sims = np.asarray(similarity, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=int)
    y_true = val_df["class_id"].astype(int).to_numpy()
    sorted_sims = np.sort(sims, axis=1)
    top1 = sorted_sims[:, -1]
    top2 = sorted_sims[:, -2]
    data: dict[str, Any] = {
        "candidate_id": val_df["candidate_id"].astype(str).to_numpy(),
        "y_true": y_true,
        "y_pred": y_pred,
    }
    for c in range(NUM_CLASSES):
        data[f"sim_{c}"] = sims[:, c]
    data["top1_similarity"] = top1
    data["top2_similarity"] = top2
    data["top1_minus_top2"] = top1 - top2
    data["image_path"] = list(image_paths_rel)
    data["y_true_name"] = [class_names[i] for i in y_true]
    data["y_pred_name"] = [class_names[i] for i in y_pred]
    for c in range(NUM_CLASSES):
        data[f"logits_{c}"] = logits[:, c]
    return pd.DataFrame(data, columns=PREDICTION_COLUMNS)


def validate_predictions_frame(df: pd.DataFrame, val_df: pd.DataFrame) -> dict[str, Any]:
    """Pre-declared protocol verification checks on the saved prediction table."""
    issues: list[str] = []
    if list(df.columns) != PREDICTION_COLUMNS:
        issues.append("column order differs from expected schema")
    if len(df) != len(val_df) or len(df) != 229:
        issues.append(f"expected 229 rows, got {len(df)} and val manifest {len(val_df)}")
    if len(df) and not df["candidate_id"].is_unique:
        issues.append("duplicate candidate_id records")
    if len(df) == len(val_df):
        if df["candidate_id"].astype(str).tolist() != val_df["candidate_id"].astype(str).tolist():
            issues.append("candidate_id order/content differs from val.csv")
        if (df["y_true"].astype(int).to_numpy() != val_df["class_id"].astype(int).to_numpy()).any():
            issues.append("y_true differs from val.csv class_id")
    sim_mat = df[SIM_COLUMNS].to_numpy(dtype=np.float64)
    logit_mat = df[LOGIT_COLUMNS].to_numpy(dtype=np.float64)
    numeric = df[SIM_COLUMNS + LOGIT_COLUMNS + ["y_true", "y_pred", "top1_similarity",
               "top2_similarity", "top1_minus_top2"]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        issues.append("NaN or infinite values present")
    if sim_mat.shape != (229, 10) or logit_mat.shape != (229, 10):
        issues.append(f"unexpected similarity/logit shape {sim_mat.shape}/{logit_mat.shape}")
    if len(sim_mat) and (sim_mat.min() < -1.0 - 1e-6 or sim_mat.max() > 1.0 + 1e-6):
        issues.append("cosine similarity outside [-1, 1] tolerance")
    if len(sim_mat) and not np.array_equal(sim_mat.argmax(axis=1), df["y_pred"].astype(int).to_numpy()):
        issues.append("y_pred is not argmax of similarity scores")
    if len(sim_mat):
        srt = np.sort(sim_mat, axis=1)
        if not np.allclose(df["top1_similarity"], srt[:, -1], atol=1e-12, rtol=0):
            issues.append("top1_similarity mismatch")
        if not np.allclose(df["top2_similarity"], srt[:, -2], atol=1e-12, rtol=0):
            issues.append("top2_similarity mismatch")
        if not np.allclose(df["top1_minus_top2"], srt[:, -1] - srt[:, -2], atol=1e-12, rtol=0):
            issues.append("top1_minus_top2 mismatch")
    if len(df):
        if not (df["y_true_name"].tolist() == [CLASS_NAMES[int(i)] for i in df["y_true"]]):
            issues.append("y_true_name mismatch")
        if not (df["y_pred_name"].tolist() == [CLASS_NAMES[int(i)] for i in df["y_pred"]]):
            issues.append("y_pred_name mismatch")
    return {"passed": not issues, "issues": issues, "n_rows": int(len(df))}


# ---------------------------------------------------------------------------
# Confusion matrix figure
# ---------------------------------------------------------------------------
def plot_confusion_matrix(confusion: Any, class_names: Sequence[str],
                          output_path: str | Path, n_total: int) -> Path:
    """Save a 10x10 raw-count confusion matrix PNG (single-hue sequential scale)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.asarray(confusion, dtype=np.int64)
    if cm.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"Confusion matrix shape {cm.shape} != (10, 10)")
    n = int(max(int(cm.max()), 1))
    # Single-hue sequential ramp (light -> dark blue), no rainbow.
    cmap = LinearSegmentedColormap.from_list(
        "clip_blues", ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]
    )
    fig, ax = plt.subplots(figsize=(9.2, 7.8), dpi=150)
    im = ax.imshow(cm, cmap=cmap, vmin=0, vmax=n, interpolation="nearest")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted class", fontsize=11)
    ax.set_ylabel("True class", fontsize=11)
    ax.set_title(f"E2 CLIP ViT-B/32 — web validation confusion matrix (n={int(n_total)})",
                 fontsize=12, pad=12)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = int(cm[i, j])
            color = "white" if v > 0.55 * n else "#1a1a1a"
            ax.text(j, i, str(v), ha="center", va="center", fontsize=8.5, color=color)
    for spine in ax.spines.values():
        spine.set_color("#c8c8c8")
    ax.tick_params(length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count (raw)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
