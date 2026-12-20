"""Manifest loading, deterministic inference and the prediction schema (Stage 12).

Only the selected dataset mode from :mod:`src.evaluation.guards` is read.
In validation mode every image path is checked against the phone-test guard
before it is opened; the phone test directory is never listed or inspected.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src import data as data_module
from src.calibration import apply_temperature, softmax
from src.evaluation import guards, protocol
from src.evaluation.model_loader import LoadedModel


class EvaluationDataError(RuntimeError):
    """Raised when evaluation data or prediction artifacts fail validation."""


PREDICTION_COLUMNS = (
    ["image_id", "true_label", "predicted_label", "confidence"]
    + [f"logits_{c}" for c in range(protocol.NUM_CLASSES)]
    + [f"prob_{c}" for c in range(protocol.NUM_CLASSES)]
    + [f"calibrated_prob_{c}" for c in range(protocol.NUM_CLASSES)]
    + [
        "calibrated_confidence", "accepted", "model_id", "seed", "checkpoint_epoch",
        "temperature", "frozen_threshold_tau", "dataset_version",
        "checkpoint_sha256", "preprocessing_id",
    ]
)

REQUIRED_VALIDATION_COLUMNS = ("candidate_id", "class_id", "class_name", "view_path")
REQUIRED_PHONE_COLUMNS = ("image_id", "filename", "class_id", "class_name", "specimen_id", "sanitized_sha256")


def load_eval_records(
    request: guards.DatasetRequest,
    *,
    expected_rows: int | None = None,
    verify_manifest_hash: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and validate the manifest for the selected dataset mode.

    Returns ``(records, manifest_info)`` where each record has
    ``image_id``, ``label``, ``image_path`` and ``relative_path``.
    """
    if request.is_phone_final:
        return _load_phone_records(request, expected_rows=expected_rows, verify_manifest_hash=verify_manifest_hash)
    return _load_validation_records(request, expected_rows=expected_rows, verify_manifest_hash=verify_manifest_hash)


def _check_labels(labels: np.ndarray, context: str) -> None:
    if labels.min() < 0 or labels.max() >= protocol.NUM_CLASSES:
        raise EvaluationDataError(f"class ids out of range in {context}")


def _load_validation_records(
    request: guards.DatasetRequest,
    *,
    expected_rows: int | None,
    verify_manifest_hash: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = request.manifest_path
    if not manifest.is_file():
        raise EvaluationDataError("validation manifest is missing")
    actual_sha = protocol.sha256_file(manifest)
    if verify_manifest_hash and actual_sha != protocol.VAL_MANIFEST_SHA256:
        raise EvaluationDataError(
            f"validation manifest SHA-256 mismatch: expected {protocol.VAL_MANIFEST_SHA256}, got {actual_sha}"
        )
    df = pd.read_csv(manifest)
    missing = [c for c in REQUIRED_VALIDATION_COLUMNS if c not in df.columns]
    if missing:
        raise EvaluationDataError(f"validation manifest missing columns: {missing}")
    n_expected = protocol.EXPECTED_VAL_ROWS if expected_rows is None else int(expected_rows)
    if len(df) != n_expected:
        raise EvaluationDataError(f"validation manifest rows: expected {n_expected}, got {len(df)}")
    if not df["candidate_id"].astype(str).is_unique:
        raise EvaluationDataError("validation manifest candidate_id values are not unique")
    labels = df["class_id"].astype(int).to_numpy()
    _check_labels(labels, "validation manifest")
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        rel = str(row["view_path"])
        image_path = Path(row["view_path"])
        if not image_path.is_absolute():
            image_path = request.project_root / image_path
        safe_path = guards.assert_validation_path_allowed(image_path, request.project_root)
        if not safe_path.is_file():
            raise EvaluationDataError(f"validation image missing: {rel}")
        label = int(row["class_id"])
        if str(row.get("class_name", protocol.CLASS_NAMES[label])) != protocol.CLASS_NAMES[label]:
            raise EvaluationDataError(f"class_name/class_id mismatch for {row['candidate_id']}")
        records.append({
            "image_id": str(row["candidate_id"]),
            "label": label,
            "image_path": str(safe_path),
            "relative_path": rel,
        })
    info = {
        "mode": request.mode.value,
        "manifest_path": protocol.VAL_MANIFEST_PATH,
        "manifest_sha256": actual_sha,
        "n_rows": len(records),
        "verified_file_hashes": 0,
    }
    return records, info


def _load_phone_records(
    request: guards.DatasetRequest,
    *,
    expected_rows: int | None,
    verify_manifest_hash: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Phone-mode manifest loader. Only reachable after the authorization guard."""
    manifest = request.manifest_path
    if not manifest.is_file():
        raise EvaluationDataError("phone manifest is missing")
    actual_sha = protocol.sha256_file(manifest)
    if verify_manifest_hash and actual_sha != protocol.TEST_PHONE_MANIFEST_SHA256:
        raise EvaluationDataError(
            "phone manifest SHA-256 does not match the frozen test-set lock "
            f"(expected {protocol.TEST_PHONE_MANIFEST_SHA256}, got {actual_sha})"
        )
    df = pd.read_csv(manifest)
    missing = [c for c in REQUIRED_PHONE_COLUMNS if c not in df.columns]
    if missing:
        raise EvaluationDataError(f"phone manifest missing columns: {missing}")
    n_expected = protocol.EXPECTED_PHONE_ROWS if expected_rows is None else int(expected_rows)
    if len(df) != n_expected:
        raise EvaluationDataError(f"phone manifest rows: expected {n_expected}, got {len(df)}")
    if not df["image_id"].astype(str).is_unique:
        raise EvaluationDataError("phone manifest image_id values are not unique")
    labels = df["class_id"].astype(int).to_numpy()
    _check_labels(labels, "phone manifest")
    records: list[dict[str, Any]] = []
    verified = 0
    for _, row in df.iterrows():
        rel = str(row["filename"])
        image_path = guards.validate_phone_image_path(request.dataset_root / rel, request)
        if not image_path.is_file():
            raise EvaluationDataError(f"phone image missing: {rel}")
        expected_sha = str(row["sanitized_sha256"])
        actual = protocol.sha256_file(image_path)
        if actual != expected_sha:
            raise EvaluationDataError(f"phone image SHA-256 mismatch for {rel}")
        verified += 1
        records.append({
            "image_id": str(row["image_id"]),
            "label": int(row["class_id"]),
            "image_path": str(image_path),
            "relative_path": rel,
            "specimen_id": str(row["specimen_id"]),
        })
    sums = request.dataset_root / "SHA256SUMS"
    sums_result = None
    if sums.is_file():
        sums_result = data_module.verify_sha256sums(request.dataset_root)
        if int(sums_result.get("bad", 0)) != 0:
            raise EvaluationDataError(f"SHA256SUMS verification failed: {sums_result}")
    info = {
        "mode": request.mode.value,
        "manifest_path": "data/test_phone/manifest.csv",
        "manifest_sha256": actual_sha,
        "n_rows": len(records),
        "verified_file_hashes": verified,
        "sha256sums": sums_result,
    }
    return records, info


class EvaluationImageDataset(Dataset):
    """Deterministic evaluation dataset backed by validated manifest records."""

    def __init__(self, records: Sequence[dict[str, Any]], transform: Any, request: guards.DatasetRequest):
        self.records = list(records)
        self.transform = transform
        self.request = request

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        path = Path(record["image_path"])
        if self.request.is_phone_final:
            guards.validate_phone_image_path(path, self.request)
        else:
            guards.assert_validation_path_allowed(path, self.request.project_root)
        with Image.open(path) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(record["label"]), int(index)


def build_eval_transform_for_protocol(preprocessing_id: str = protocol.PREPROCESSING_ID):
    """Return the exact frozen E0/E1 evaluation transform (no alternatives)."""
    if preprocessing_id != protocol.PREPROCESSING_ID:
        raise EvaluationDataError(
            f"unsupported preprocessing_id {preprocessing_id!r}; only {protocol.PREPROCESSING_ID!r} is frozen for E0/E1"
        )
    return data_module.build_eval_transform()


def verify_logits_and_labels(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    n_expected: int | None = None,
    num_classes: int = protocol.NUM_CLASSES,
) -> dict[str, Any]:
    """Check finite values, shapes and label range of inference outputs."""
    logits = np.asarray(logits)
    labels = np.asarray(labels)
    if logits.ndim != 2 or logits.shape[1] != int(num_classes):
        raise EvaluationDataError(f"logits shape must be (N, {num_classes}), got {logits.shape}")
    if labels.ndim != 1 or len(labels) != logits.shape[0]:
        raise EvaluationDataError(f"labels shape {labels.shape} does not match logits rows {logits.shape[0]}")
    if logits.shape[0] == 0:
        raise EvaluationDataError("no predictions were produced")
    if n_expected is not None and logits.shape[0] != int(n_expected):
        raise EvaluationDataError(f"expected {n_expected} predictions, got {logits.shape[0]}")
    if not np.all(np.isfinite(logits)):
        raise EvaluationDataError("logits contain NaN or Inf")
    if not np.all(np.isfinite(labels.astype(np.float64))):
        raise EvaluationDataError("labels contain NaN or Inf")
    labels_int = labels.astype(int)
    if not np.array_equal(labels_int, labels):
        raise EvaluationDataError("labels are not integers")
    if labels_int.min() < 0 or labels_int.max() >= int(num_classes):
        raise EvaluationDataError(f"labels outside [0, {num_classes - 1}]")
    return {"n": int(logits.shape[0]), "n_classes": int(num_classes)}


def run_inference(
    model: torch.nn.Module,
    dataset: Dataset,
    *,
    device: str | torch.device = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Deterministic inference: model.eval(), inference_mode, fixed order, no augmentation."""
    if int(batch_size) < 1:
        raise EvaluationDataError("batch_size must be >= 1")
    torch_device = torch.device(device)
    loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=False, num_workers=0)
    model.eval()
    logits_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    index_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for images, labels, indices in loader:
            images = images.to(torch_device)
            logits = model(images)
            logits_parts.append(logits.detach().float().cpu())
            label_parts.append(labels.detach().long().cpu())
            index_parts.append(indices.detach().long().cpu())
    logits_t = torch.cat(logits_parts, dim=0)
    labels_t = torch.cat(label_parts, dim=0)
    indices_t = torch.cat(index_parts, dim=0)
    logits = logits_t.numpy()
    labels = labels_t.numpy()
    indices = indices_t.numpy()
    verify_logits_and_labels(logits, labels, n_expected=len(dataset))
    return {"logits": logits, "labels": labels, "indices": indices}


def build_prediction_frame(
    inference_result: dict[str, Any],
    records: Sequence[dict[str, Any]],
    loaded_model: LoadedModel,
    temperature: float,
    threshold_tau: float,
    preprocessing_id: str = protocol.PREPROCESSING_ID,
) -> pd.DataFrame:
    """Assemble the full prediction artifact schema with provenance and calibration/selective fields."""
    temperature = float(temperature)
    threshold_tau = float(threshold_tau)
    if not (np.isfinite(temperature) and temperature > 0):
        raise EvaluationDataError("temperature must be finite and > 0")
    if not (0.0 <= threshold_tau <= 1.0):
        raise EvaluationDataError("threshold_tau must be in [0, 1]")
    logits = np.asarray(inference_result["logits"])
    labels = np.asarray(inference_result["labels"])
    indices = np.asarray(inference_result["indices"])
    if not np.array_equal(np.sort(indices), np.arange(len(records))):
        raise EvaluationDataError("inference indices do not cover the dataset exactly once")
    order = np.argsort(indices)
    logits = logits[order]
    labels = labels[order]
    expected_labels = np.array([int(records[i]["label"]) for i in range(len(records))], dtype=int)
    if not np.array_equal(labels.astype(int), expected_labels):
        raise EvaluationDataError("inference labels do not match dataset labels")
    verify_logits_and_labels(logits, labels, n_expected=len(records))

    logits64 = logits.astype(np.float64)
    probs = softmax(logits64)
    predicted = logits.argmax(axis=1).astype(int)
    if not np.array_equal(predicted, probs.argmax(axis=1)):
        raise EvaluationDataError("predicted_label is not argmax of probabilities")
    confidence = probs.max(axis=1)
    calibrated_probs = apply_temperature(logits64, temperature)
    calibrated_predicted = calibrated_probs.argmax(axis=1)
    if not np.array_equal(calibrated_predicted, predicted):
        raise EvaluationDataError("temperature scaling changed argmax (protocol invariant violated)")
    calibrated_confidence = calibrated_probs.max(axis=1)
    accepted = confidence >= threshold_tau

    data: dict[str, Any] = {
        "image_id": [records[i]["image_id"] for i in range(len(records))],
        "true_label": labels.astype(int),
        "predicted_label": predicted,
        "confidence": confidence,
    }
    for c in range(protocol.NUM_CLASSES):
        data[f"logits_{c}"] = logits[:, c].astype(np.float32)
    for c in range(protocol.NUM_CLASSES):
        data[f"prob_{c}"] = probs[:, c]
    for c in range(protocol.NUM_CLASSES):
        data[f"calibrated_prob_{c}"] = calibrated_probs[:, c]
    data.update({
        "calibrated_confidence": calibrated_confidence,
        "accepted": accepted.astype(bool),
        "model_id": [loaded_model.model_name] * len(records),
        "seed": np.full(len(records), int(loaded_model.seed), dtype=int),
        "checkpoint_epoch": np.full(len(records), int(loaded_model.checkpoint_epoch), dtype=int),
        "temperature": np.full(len(records), temperature, dtype=float),
        "frozen_threshold_tau": np.full(len(records), threshold_tau, dtype=float),
        "dataset_version": [protocol.DATASET_VERSION] * len(records),
        "checkpoint_sha256": [loaded_model.checkpoint_sha256] * len(records),
        "preprocessing_id": [preprocessing_id] * len(records),
    })
    frame = pd.DataFrame(data)
    frame = frame[list(PREDICTION_COLUMNS)]
    validate_prediction_frame(frame, n_expected=len(records), temperature=temperature, threshold_tau=threshold_tau)
    return frame


def validate_prediction_frame(
    frame: pd.DataFrame,
    *,
    n_expected: int | None = None,
    temperature: float | None = None,
    threshold_tau: float | None = None,
    num_classes: int = protocol.NUM_CLASSES,
) -> dict[str, Any]:
    """Validate probability shape, finiteness, consistency and provenance fields."""
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise EvaluationDataError(f"prediction frame missing columns: {missing}")
    if n_expected is not None and len(frame) != int(n_expected):
        raise EvaluationDataError(f"prediction rows: expected {n_expected}, got {len(frame)}")
    if len(frame) == 0:
        raise EvaluationDataError("prediction frame is empty")
    if not frame["image_id"].astype(str).is_unique:
        raise EvaluationDataError("prediction image_id values are not unique")
    try:
        logits = frame[[f"logits_{c}" for c in range(num_classes)]].to_numpy(dtype=np.float64)
        probs = frame[[f"prob_{c}" for c in range(num_classes)]].to_numpy(dtype=np.float64)
        cal_probs = frame[[f"calibrated_prob_{c}" for c in range(num_classes)]].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise EvaluationDataError(f"non-numeric logits/probabilities: {exc}") from exc
    for name, arr in (("logits", logits), ("prob", probs), ("calibrated_prob", cal_probs)):
        if not np.all(np.isfinite(arr)):
            raise EvaluationDataError(f"{name} contain NaN or Inf")
    if np.any(probs < -1e-12) or np.any(probs > 1.0 + 1e-12):
        raise EvaluationDataError("prob values outside [0, 1]")
    if np.any(cal_probs < -1e-12) or np.any(cal_probs > 1.0 + 1e-12):
        raise EvaluationDataError("calibrated_prob values outside [0, 1]")
    sum_dev = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
    cal_sum_dev = float(np.max(np.abs(cal_probs.sum(axis=1) - 1.0)))
    if sum_dev > 1e-6 or cal_sum_dev > 1e-6:
        raise EvaluationDataError(f"probability rows do not sum to 1 (max dev {sum_dev:.2e}, {cal_sum_dev:.2e})")
    y_true = frame["true_label"].to_numpy(dtype=int)
    y_pred = frame["predicted_label"].to_numpy(dtype=int)
    for name, arr in (("true_label", y_true), ("predicted_label", y_pred)):
        if arr.min() < 0 or arr.max() >= num_classes:
            raise EvaluationDataError(f"{name} outside [0, {num_classes - 1}]")
    if not np.array_equal(y_pred, logits.argmax(axis=1)):
        raise EvaluationDataError("predicted_label != argmax(logits)")
    if not np.array_equal(y_pred, probs.argmax(axis=1)):
        raise EvaluationDataError("predicted_label != argmax(prob)")
    if not np.array_equal(y_pred, cal_probs.argmax(axis=1)):
        raise EvaluationDataError("temperature scaling changed argmax")
    if float(np.max(np.abs(frame["confidence"].to_numpy(dtype=float) - probs.max(axis=1)))) > 1e-9:
        raise EvaluationDataError("confidence != max(prob)")
    if float(np.max(np.abs(frame["calibrated_confidence"].to_numpy(dtype=float) - cal_probs.max(axis=1)))) > 1e-9:
        raise EvaluationDataError("calibrated_confidence != max(calibrated_prob)")
    if temperature is not None:
        temps = frame["temperature"].to_numpy(dtype=float)
        if not np.allclose(temps, float(temperature), rtol=0, atol=1e-15):
            raise EvaluationDataError("temperature column does not match the frozen value")
    if threshold_tau is not None:
        taus = frame["frozen_threshold_tau"].to_numpy(dtype=float)
        if not np.allclose(taus, float(threshold_tau), rtol=0, atol=1e-15):
            raise EvaluationDataError("frozen_threshold_tau column does not match the frozen value")
        accepted = frame["accepted"].to_numpy(dtype=bool)
        expected_accepted = frame["confidence"].to_numpy(dtype=float) >= float(threshold_tau)
        if not np.array_equal(accepted, expected_accepted):
            raise EvaluationDataError("accepted != (confidence >= frozen_threshold_tau)")
    for col in ("model_id", "dataset_version", "checkpoint_sha256", "preprocessing_id"):
        if frame[col].astype(str).nunique() != 1:
            raise EvaluationDataError(f"{col} must be constant within one run prediction file")
    ckpt_sha = str(frame["checkpoint_sha256"].iloc[0])
    if len(ckpt_sha) != 64 or any(ch not in "0123456789abcdef" for ch in ckpt_sha):
        raise EvaluationDataError("checkpoint_sha256 is not a valid SHA-256 hex digest")
    return {
        "n_rows": int(len(frame)),
        "probability_sum_max_abs_dev": sum_dev,
        "calibrated_probability_sum_max_abs_dev": cal_sum_dev,
        "n_accepted": int(frame["accepted"].sum()),
    }


def save_prediction_frame(frame: pd.DataFrame, path: str | Path) -> Path:
    """Atomic save; refuses to overwrite an existing prediction artifact."""
    from src import train

    target = Path(path)
    if target.exists():
        raise EvaluationDataError(f"refusing to overwrite existing prediction file: {target.name}")
    train.atomic_write_dataframe(frame, target)
    return target


__all__ = [
    "EvaluationDataError", "PREDICTION_COLUMNS", "REQUIRED_VALIDATION_COLUMNS",
    "REQUIRED_PHONE_COLUMNS", "load_eval_records", "EvaluationImageDataset",
    "build_eval_transform_for_protocol", "verify_logits_and_labels", "run_inference",
    "build_prediction_frame", "validate_prediction_frame", "save_prediction_frame",
]
