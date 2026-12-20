"""Classification, calibration and selective-prediction metrics (Stage 12).

All metric definitions reuse the frozen Stage 7 helpers from
``src.calibration`` (ECE binning convention, NLL, Brier, macro-F1, AURC,
selective macro-F1).  The final evaluation uses *frozen* temperatures and
thresholds; nothing is refitted here.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.calibration import (
    CLASS_NAMES,
    ECE_BINS_PRIMARY,
    ECE_BINS_SENSITIVITY,
    LABELS,
    NUM_CLASSES,
    apply_temperature,
    aurc_prereg,
    aurc_tie_aware_step,
    classification_metrics,
    ece_bins,
    selective_macro_f1,
    softmax,
)


class MetricsError(ValueError):
    """Raised for invalid metric inputs."""


def _to_builtin(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats to JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return value if math.isfinite(value) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_builtin(obj.tolist())
    return obj


def selective_at_fixed_threshold(
    confidence: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    tau: float,
    confidence_type: str = "uncalibrated_max_softmax",
) -> dict[str, Any]:
    """Selective-prediction metrics at a FROZEN threshold (no threshold computation).

    Accept if ``confidence >= tau`` (ties accepted).  Empty accepted set yields
    NaN selective accuracy/risk/gain/selective-Macro-F1 (consistent with the
    Stage 7 convention); coverage is always reported.
    """
    s = np.asarray(confidence, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=int).reshape(-1)
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    if not (len(s) == len(yp) == len(yt)) or len(s) == 0:
        raise MetricsError("confidence, y_pred and y_true must have the same non-zero length")
    if not np.all(np.isfinite(s)):
        raise MetricsError("confidence contains NaN or Inf")
    tau = float(tau)
    if not (0.0 <= tau <= 1.0):
        raise MetricsError("tau must be in [0, 1]")
    accepted = s >= tau
    n = int(len(s))
    n_acc = int(accepted.sum())
    full_acc = float(np.mean(yp == yt))
    ties = int(np.sum(s == tau))
    if n_acc == 0:
        sel_acc = float("nan")
        sel_risk = float("nan")
        gain = float("nan")
        sel_f1 = float("nan")
    else:
        sel_acc = float(np.mean(yp[accepted] == yt[accepted]))
        sel_risk = float(1.0 - sel_acc)
        gain = float(sel_acc - full_acc)
        sel_f1 = float(selective_macro_f1(yt, yp, accepted))
    accepted_per_class = {CLASS_NAMES[c]: int(np.sum(accepted & (yt == c))) for c in LABELS}
    return {
        "confidence_type": confidence_type,
        "confidence_threshold": tau,
        "n_total": n,
        "n_accepted": n_acc,
        "n_ties_at_threshold": ties,
        "actual_coverage": float(n_acc / n),
        "selective_accuracy": sel_acc,
        "selective_risk": sel_risk,
        "selective_gain": gain,
        "selective_macro_f1": sel_f1,
        "full_coverage_accuracy": full_acc,
        "inclusion_rule": "accept if confidence >= tau (ties accepted)",
        "accepted_per_class": accepted_per_class,
        "aurc_prereg": float(aurc_prereg(s, yp, yt)),
        "aurc_tie_aware_step": float(aurc_tie_aware_step(s, yp, yt)),
    }


def _classification_block(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    metrics = classification_metrics(y_true, y_pred, probs)
    return {
        "accuracy": float(metrics["accuracy"]),
        "macro_precision": float(metrics["macro_precision"]),
        "macro_recall": float(metrics["macro_recall"]),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "nll": float(metrics["nll"]),
        "brier": float(metrics["brier"]),
        "ece15": float(metrics["ece15"]),
        "ece10": float(metrics["ece10"]),
        "ece20": float(metrics["ece20"]),
        "mean_confidence": float(metrics["mean_confidence"]),
        "median_confidence": float(metrics["median_confidence"]),
    }


def compute_prediction_metrics(
    pred_df: pd.DataFrame,
    temperature: float,
    threshold_tau: float,
    secondary_threshold_tau: float | None = None,
) -> dict[str, Any]:
    """Compute the full frozen-protocol metric set from one prediction frame.

    Uses the frozen temperature and threshold(s) supplied by the caller; no
    parameter is estimated from the predictions.
    """
    temperature = float(temperature)
    threshold_tau = float(threshold_tau)
    if not (np.isfinite(temperature) and temperature > 0):
        raise MetricsError("temperature must be finite and > 0")
    y_true = pred_df["true_label"].to_numpy(dtype=int)
    y_pred = pred_df["predicted_label"].to_numpy(dtype=int)
    logits = pred_df[[f"logits_{c}" for c in range(NUM_CLASSES)]].to_numpy(dtype=np.float64)
    probs = pred_df[[f"prob_{c}" for c in range(NUM_CLASSES)]].to_numpy(dtype=np.float64)
    if not np.allclose(probs, softmax(logits), rtol=0, atol=1e-6):
        # The stored logits are float32; recompute from the stored probabilities for metrics.
        probs = softmax(logits)
    if not np.array_equal(y_pred, probs.argmax(axis=1)):
        raise MetricsError("predicted_label != argmax(prob)")

    baseline = _classification_block(y_true, y_pred, probs)

    probs_cal = apply_temperature(logits, temperature)
    if not np.array_equal(probs_cal.argmax(axis=1), y_pred):
        raise MetricsError("temperature scaling changed argmax")
    calibrated = _classification_block(y_true, y_pred, probs_cal)
    if abs(calibrated["accuracy"] - baseline["accuracy"]) > 0 or abs(calibrated["macro_f1"] - baseline["macro_f1"]) > 0:
        raise MetricsError("accuracy/Macro-F1 changed after temperature scaling")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    per_class = [
        {
            "class_id": c, "class_name": CLASS_NAMES[c],
            "precision": float(precision[c]), "recall": float(recall[c]),
            "f1": float(f1[c]), "support": int(support[c]),
        }
        for c in LABELS
    ]
    raw_cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    row_sums = raw_cm.sum(axis=1, keepdims=True)
    row_norm = np.divide(raw_cm, row_sums, out=np.zeros_like(raw_cm, dtype=np.float64), where=row_sums > 0)

    conf_before = probs.max(axis=1)
    conf_after = probs_cal.max(axis=1)
    correct = (y_pred == y_true).astype(float)
    ece15_before, rows_before = ece_bins(conf_before, correct, ECE_BINS_PRIMARY)
    ece15_after, rows_after = ece_bins(conf_after, correct, ECE_BINS_PRIMARY)
    if abs(ece15_before - baseline["ece15"]) > 1e-12 or abs(ece15_after - calibrated["ece15"]) > 1e-12:
        raise MetricsError("ECE binning inconsistency")

    selective_primary = selective_at_fixed_threshold(
        conf_before, y_pred, y_true, threshold_tau, confidence_type="uncalibrated_max_softmax (primary)"
    )
    selective_secondary = None
    if secondary_threshold_tau is not None:
        selective_secondary = selective_at_fixed_threshold(
            conf_after, y_pred, y_true, float(secondary_threshold_tau),
            confidence_type="temperature_scaled_max_softmax (secondary)",
        )

    result = {
        "n": int(len(y_true)),
        "temperature": temperature,
        "threshold_tau": threshold_tau,
        "baseline": baseline,
        "calibrated": calibrated,
        "delta": {
            "nll": float(calibrated["nll"] - baseline["nll"]),
            "ece15": float(calibrated["ece15"] - baseline["ece15"]),
            "ece10": float(calibrated["ece10"] - baseline["ece10"]),
            "ece20": float(calibrated["ece20"] - baseline["ece20"]),
            "brier": float(calibrated["brier"] - baseline["brier"]),
            "accuracy": 0.0,
            "macro_f1": 0.0,
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "raw": raw_cm.astype(int).tolist(),
            "row_normalized": row_norm.tolist(),
        },
        "selective": {
            "primary": selective_primary,
            "secondary": selective_secondary,
        },
        "reliability": {
            "bins": ECE_BINS_PRIMARY,
            "baseline": rows_before,
            "calibrated": rows_after,
        },
        "invariants": {
            "temperature_changes_argmax": False,
            "accuracy_change": 0.0,
            "macro_f1_change": 0.0,
        },
    }
    return _to_builtin(result)


__all__ = [
    "MetricsError", "selective_at_fixed_threshold", "compute_prediction_metrics", "_to_builtin",
]
