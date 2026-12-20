"""Verified model loading for the guarded evaluation pipeline (Stage 12).

- E0/E1 checkpoints are verified against the frozen SHA-256 / size / metadata
  identities from ``protocol.FROZEN_RUNS`` before any weight is loaded.
- Loading uses ``torch.load(..., weights_only=True)`` and ``load_state_dict(strict=True)``.
- E2 CLIP is NOT re-run by the confirmatory pipeline; only its frozen artifacts
  and recorded configuration are verified (exploratory, outside H1–H4).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

from src import models as models_module
from src.evaluation import protocol


class ModelVerificationError(RuntimeError):
    """Raised when a checkpoint or model identity fails verification."""


@dataclass
class LoadedModel:
    model: torch.nn.Module
    run_id: str
    model_name: str
    seed: int
    checkpoint_kind: str
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    checkpoint_epoch: int
    config_hash: str
    dataset_version: str
    preprocessing_id: str
    n_parameters: int
    load_mode: str = "weights_only=True"


def _load_checkpoint_payload(path: Path, *, allow_trusted_fallback: bool = False) -> tuple[dict[str, Any], str]:
    """Load a checkpoint payload.

    ``best_model.pt`` payloads load with ``weights_only=True``.  ``last_checkpoint.pt``
    payloads additionally contain NumPy arrays (optimizer/RNG/history state) that
    are rejected by the weights-only unpickler, so for those files (and only
    after their SHA-256 and size have been verified against the frozen
    protocol) the function falls back to ``weights_only=False`` and records the
    load mode.
    """
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        load_mode = "weights_only=True"
    except Exception as exc:  # noqa: BLE001
        if not allow_trusted_fallback:
            raise ModelVerificationError(f"failed to load checkpoint with weights_only=True: {exc}") from exc
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc2:  # noqa: BLE001
            raise ModelVerificationError(f"failed to load trusted checkpoint after SHA-256 verification: {exc2}") from exc2
        load_mode = "weights_only=False (trusted SHA-256-verified fallback)"
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ModelVerificationError("checkpoint payload is not a dictionary with model_state_dict")
    return payload, load_mode


def verify_checkpoint_file(path: str | Path, expected_sha256: str, expected_size_bytes: int | None = None) -> dict[str, Any]:
    """Verify checkpoint existence, size and SHA-256 against frozen values."""
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise ModelVerificationError(f"checkpoint file missing: {checkpoint.name}")
    size = int(checkpoint.stat().st_size)
    if expected_size_bytes is not None and size != int(expected_size_bytes):
        raise ModelVerificationError(
            f"checkpoint size mismatch for {checkpoint.name}: expected {expected_size_bytes}, got {size}"
        )
    actual = protocol.sha256_file(checkpoint)
    if actual != expected_sha256:
        raise ModelVerificationError(
            f"checkpoint SHA-256 mismatch for {checkpoint.name}: expected {expected_sha256}, got {actual}"
        )
    return {"sha256": actual, "size_bytes": size}


def verify_checkpoint_metadata(
    payload: dict[str, Any],
    entry: dict[str, Any],
    checkpoint_kind: str,
) -> dict[str, Any]:
    """Verify checkpoint payload metadata against the frozen run identity."""
    spec = entry["checkpoints"][checkpoint_kind]
    expected_fields = {
        "model": entry["model"],
        "seed": int(entry["seed"]),
        "config_hash": entry["config_hash"],
        "dataset_version": protocol.DATASET_VERSION,
    }
    for key, expected in expected_fields.items():
        actual = payload.get(key)
        if key == "seed":
            actual_cmp: Any = int(actual) if actual is not None else None
        else:
            actual_cmp = actual
        if actual_cmp != expected:
            raise ModelVerificationError(
                f"checkpoint metadata mismatch for {key}: expected {expected!r}, got {actual!r}"
            )
    epoch_key = spec.get("epoch_key", "epoch")
    if epoch_key not in payload:
        raise ModelVerificationError(f"checkpoint metadata missing {epoch_key!r}")
    if int(payload[epoch_key]) != int(spec["epoch"]):
        raise ModelVerificationError(
            f"checkpoint epoch mismatch for {epoch_key}: expected {spec['epoch']}, got {payload[epoch_key]}"
        )
    if checkpoint_kind == "last" and "total_epochs" in payload and int(payload["total_epochs"]) != 5:
        raise ModelVerificationError(f"last_checkpoint total_epochs != 5: {payload['total_epochs']}")
    return {"model": entry["model"], "seed": int(entry["seed"]), "epoch": int(payload[epoch_key])}


def verify_state_dict_and_architecture(
    state_dict: dict[str, torch.Tensor],
    model_name: str,
    num_classes: int = protocol.NUM_CLASSES,
) -> tuple[torch.nn.Module, int]:
    """Build the approved architecture and verify strict state-dict compatibility."""
    if model_name not in protocol.EXPECTED_PARAM_COUNTS:
        raise ModelVerificationError(f"unknown model {model_name!r}")
    # Verify the classifier head shape encodes the frozen class count.
    if model_name == "scratchcnn":
        head_key = "classifier.2.weight"
        expected_in = 256
    else:
        head_key = "fc.weight"
        expected_in = 512
    if head_key not in state_dict:
        raise ModelVerificationError(f"checkpoint state_dict missing head weight {head_key}")
    head_shape = tuple(state_dict[head_key].shape)
    if head_shape != (int(num_classes), expected_in):
        raise ModelVerificationError(
            f"wrong class count / head shape for {model_name}: expected ({num_classes}, {expected_in}), got {head_shape}"
        )
    model = models_module.build_model(model_name, num_classes=num_classes, pretrained_resnet=False)
    n_params = models_module.count_total_parameters(model)
    if n_params != protocol.EXPECTED_PARAM_COUNTS[model_name]:
        raise ModelVerificationError(
            f"parameter count mismatch for {model_name}: expected {protocol.EXPECTED_PARAM_COUNTS[model_name]}, got {n_params}"
        )
    try:
        result = model.load_state_dict(state_dict, strict=True)
    except Exception as exc:  # noqa: BLE001
        raise ModelVerificationError(f"strict state_dict load failed for {model_name}: {exc}") from exc
    if result.missing_keys or result.unexpected_keys:
        raise ModelVerificationError(
            f"state_dict key mismatch for {model_name}: missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    return model, int(n_params)


def load_e0_e1_model(
    project_root: str | Path,
    run_id: str,
    checkpoint_kind: str = "best",
    device: str | torch.device = "cpu",
    expected_entry: dict[str, Any] | None = None,
) -> LoadedModel:
    """Load and verify one E0/E1 checkpoint.

    ``expected_entry`` may be supplied by tests; by default the frozen identity
    from ``protocol.FROZEN_RUNS`` is used.
    """
    root = Path(project_root)
    if expected_entry is None:
        if run_id not in protocol.FROZEN_RUNS:
            raise ModelVerificationError(f"unknown run_id {run_id!r}")
        entry = protocol.FROZEN_RUNS[run_id]
        frozen_run = True
    else:
        entry = expected_entry
        frozen_run = False
    if checkpoint_kind not in entry["checkpoints"]:
        raise ModelVerificationError(f"checkpoint kind must be 'best' or 'last', got {checkpoint_kind!r}")
    spec = entry["checkpoints"][checkpoint_kind]
    rel_path = spec["path"]
    checkpoint_path = Path(rel_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = root / checkpoint_path
    file_info = verify_checkpoint_file(checkpoint_path, spec["sha256"], spec.get("size_bytes"))
    payload, load_mode = _load_checkpoint_payload(
        checkpoint_path, allow_trusted_fallback=(checkpoint_kind == "last")
    )
    meta = verify_checkpoint_metadata(payload, entry, checkpoint_kind)

    # Cross-check against the frozen run_status.json for real protocol runs.
    if frozen_run:
        status_path = root / "experiments" / "runs" / run_id / "run_status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text(encoding="utf-8"))
            if status.get("status") != "completed":
                raise ModelVerificationError(f"run_status for {run_id} is not completed")
            if status.get("config_hash") != entry["config_hash"] or status.get("dataset_version") != protocol.DATASET_VERSION:
                raise ModelVerificationError(f"run_status identity mismatch for {run_id}")
            if int(status.get("seed", -1)) != int(entry["seed"]) or status.get("model") != entry["model"]:
                raise ModelVerificationError(f"run_status model/seed mismatch for {run_id}")
            if checkpoint_kind == "best":
                if int(status.get("best_epoch", -1)) != meta["epoch"]:
                    raise ModelVerificationError(f"best_epoch mismatch with run_status for {run_id}")
                if "val_macro_f1" in payload and abs(float(payload["val_macro_f1"]) - float(status["best_val_macro_f1"])) > 1e-12:
                    raise ModelVerificationError(f"checkpoint val_macro_f1 mismatch with run_status for {run_id}")
            else:
                if int(status.get("completed_epochs", -1)) != meta["epoch"]:
                    raise ModelVerificationError(f"completed_epochs mismatch with run_status for {run_id}")

    model, n_params = verify_state_dict_and_architecture(
        payload["model_state_dict"], entry["model"], num_classes=protocol.NUM_CLASSES
    )
    torch_device = torch.device(device)
    model = model.to(torch_device)
    model.eval()
    return LoadedModel(
        model=model,
        run_id=run_id,
        model_name=entry["model"],
        seed=int(entry["seed"]),
        checkpoint_kind=checkpoint_kind,
        checkpoint_path=rel_path,
        checkpoint_sha256=file_info["sha256"],
        checkpoint_size_bytes=int(file_info["size_bytes"]),
        checkpoint_epoch=int(meta["epoch"]),
        config_hash=entry["config_hash"],
        dataset_version=protocol.DATASET_VERSION,
        preprocessing_id=protocol.PREPROCESSING_ID,
        n_parameters=int(n_params),
        load_mode=load_mode,
    )


def verify_clip_frozen_reference(project_root: str | Path) -> dict[str, Any]:
    """Verify the frozen E2 exploratory artifacts without loading or running CLIP."""
    root = Path(project_root)
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    cfg = protocol.load_verified_json(root, "experiments/clip/config.json")
    meta = protocol.load_verified_json(root, "experiments/clip/run_metadata.json")
    metrics = protocol.load_verified_json(root, "experiments/clip/metrics.json")
    pred_path = root / "experiments/clip/val_predictions.csv"
    pred_sha_expected = protocol.FROZEN_ARTIFACT_SHA256["experiments/clip/val_predictions.csv"]
    pred_sha = protocol.sha256_file(pred_path) if pred_path.is_file() else None
    add("CLIP val_predictions.csv frozen SHA-256", pred_sha == pred_sha_expected)
    frozen = protocol.CLIP_FROZEN

    add("CLIP model identifier", cfg.get("model", {}).get("identifier") == frozen["model_id"])
    add("CLIP resolved revision", cfg.get("model", {}).get("resolved_revision") == frozen["revision"])
    weight_info = cfg.get("model", {}).get("weight_files_sha256", {}).get(frozen["weight_file"], {})
    add("CLIP weight SHA-256", weight_info.get("sha256") == frozen["weight_sha256"])
    add("CLIP weight size", int(weight_info.get("size_bytes", -1)) == frozen["weight_size_bytes"])
    prompts = cfg.get("prompts", {}).get("prompts_in_class_id_order")
    add("CLIP frozen prompts list", prompts == frozen["prompts"])
    import hashlib
    computed_prompt_hash = hashlib.sha256("\n".join(prompts or []).encode("utf-8")).hexdigest()
    add("CLIP prompt-list SHA-256", computed_prompt_hash == frozen["prompt_list_sha256"])

    proc = meta.get("processor_configuration", {})
    expected_proc = {
        "do_resize": True,
        "size": {"shortest_edge": 224},
        "resample": 3,
        "do_center_crop": True,
        "crop_size": {"height": 224, "width": 224},
        "do_rescale": True,
        "do_convert_rgb": True,
    }
    for key, expected in expected_proc.items():
        add(f"CLIP processor {key}", proc.get(key) == expected)
    add("CLIP processor rescale_factor", abs(float(proc.get("rescale_factor", 0.0)) - 1.0 / 255.0) < 1e-15)
    add("CLIP processor image_mean", np.allclose(proc.get("image_mean", []), [0.48145466, 0.4578275, 0.40821073], atol=0, rtol=0))
    add("CLIP processor image_std", np.allclose(proc.get("image_std", []), [0.26862954, 0.26130258, 0.27577711], atol=0, rtol=0))
    add("CLIP tokenizer max length", int(meta.get("tokenizer_max_length", -1)) == 77)
    logit_scale = meta.get("logit_scale", {})
    add("CLIP raw logit scale", abs(float(logit_scale.get("raw", 0.0)) - frozen["logit_scale_raw"]) < 1e-12)

    pred = pd.read_csv(pred_path)
    add("CLIP predictions rows = 229", len(pred) == protocol.EXPECTED_VAL_ROWS)
    sim = pred[[f"sim_{c}" for c in range(protocol.NUM_CLASSES)]].to_numpy(dtype=np.float64)
    logits = pred[[f"logits_{c}" for c in range(protocol.NUM_CLASSES)]].to_numpy(dtype=np.float64)
    scale = float(np.exp(frozen["logit_scale_raw"]))
    add("CLIP logits = similarity * exp(logit_scale)", float(np.max(np.abs(logits - sim * scale))) < 1e-4)
    add("CLIP y_pred = argmax(similarity)", bool(np.array_equal(pred["y_pred"].to_numpy(), sim.argmax(axis=1))))
    y_true = pred["y_true"].to_numpy(dtype=int)
    y_pred = pred["y_pred"].to_numpy(dtype=int)
    accuracy = float(np.mean(y_true == y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=protocol.LABELS, average="macro", zero_division=0
    )
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    nll = float(-np.mean(log_probs[np.arange(len(y_true)), y_true]))
    recomputed = {
        "accuracy": accuracy, "macro_precision": float(precision),
        "macro_recall": float(recall), "macro_f1": float(f1), "nll": nll,
    }
    for key, value in recomputed.items():
        add(f"CLIP metrics.json {key} matches recomputation",
            abs(float(metrics.get(key, float("nan"))) - value) < 1e-9,
            f"{value:.12f}")

    passed = all(c["passed"] for c in checks)
    return {
        "status": "PASS" if passed else "FAIL",
        "experiment": "E2",
        "scope": "exploratory; outside H1–H4; validated on frozen web-validation artifacts only (no CLIP inference)",
        "n_checks": len(checks),
        "n_failed": sum(1 for c in checks if not c["passed"]),
        "checks": checks,
        "recomputed_metrics": recomputed,
    }


__all__ = [
    "ModelVerificationError", "LoadedModel", "verify_checkpoint_file",
    "verify_checkpoint_metadata", "verify_state_dict_and_architecture",
    "load_e0_e1_model", "verify_clip_frozen_reference",
]
