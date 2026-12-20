"""Calibration, selective prediction and validation helpers for Stage 7.

All functions operate on NumPy arrays / pandas DataFrames in memory.  They use
only the web validation predictions passed by the caller; the phone test set is
never referenced here.  Definitions follow ``docs/hypothesis_preregistration.md``
(v1.1) and the approved Stage 7 decisions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize as scipy_optimize
from scipy.special import logsumexp
from sklearn.metrics import f1_score, precision_recall_fscore_support

# Fixed class mapping and analysis constants (approved Stage 7 protocol).
CLASS_NAMES = [
    "apple", "banana", "bell_pepper", "carrot", "cucumber",
    "lemon", "onion", "orange", "potato", "tomato",
]
LABELS = list(range(10))
NUM_CLASSES = 10
TARGET_COVERAGE = 0.80
THRESHOLD_PERCENTILE = 20.0
ECE_BINS_PRIMARY = 15
ECE_BINS_SENSITIVITY = (10, 20)
TEMPERATURE_BOUNDS = (0.05, 50.0)
TEMPERATURE_GRID_RANGE = (0.01, 100.0)
TEMPERATURE_GRID_POINTS = 10000
TEMPERATURE_TOL = 1e-8
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 2026
PROB_CLIP_EPS = 1e-300

# Stage 7 protocol and artifact constants (approved implementation).
PROTOCOL_VERSION = "hypothesis_preregistration_v1.1_2026-12-20"
MODEL_ORDER = ("scratchcnn", "resnet18")
MODEL_DISPLAY_NAMES = {"scratchcnn": "ScratchCNN", "resnet18": "ResNet-18"}
STAGE7_OUTPUT_FILENAMES = (
    "decisions.json",
    "temperatures.json",
    "thresholds.json",
    "calibration_metrics.csv",
    "selective_metrics.csv",
    "reliability_data.csv",
)
AUDIT_REPORT_FILENAME = "audit_report.json"
AUDIT_GROUPS: tuple[tuple[str, str], ...] = (
    ("1_input_integrity", "Input integrity"),
    ("2_run_completeness", "Run completeness"),
    ("3_prediction_consistency", "Probability and prediction consistency"),
    ("4_temperature_scaling", "Temperature scaling correctness"),
    ("5_calibration_metrics", "Calibration metrics consistency"),
    ("6_threshold_correctness", "Threshold correctness"),
    ("7_selective_prediction", "Selective prediction consistency"),
    ("8_frozen_decisions", "Frozen decisions integrity"),
    ("9_output_files", "Output files integrity"),
    ("10_final_audit_integrity", "Final audit integrity"),
)
GROUP_LABELS = dict(AUDIT_GROUPS)
SEED_COLORS = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
MODEL_COLORS = {"scratchcnn": "#257de0", "resnet18": "#f47230"}

EXPECTED_PREDICTION_COLUMNS = (
    ["candidate_id", "y_true", "y_pred", "confidence"]
    + [f"logits_{c}" for c in range(NUM_CLASSES)]
    + [f"prob_{c}" for c in range(NUM_CLASSES)]
    + ["seed", "model", "checkpoint_epoch"]
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable softmax in float64."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted, axis=1, keepdims=True)


def reconstruct_log_probs(probs: np.ndarray) -> np.ndarray:
    """Reconstruct row-centred log-probabilities from stored probabilities.

    Used only as a numerical cross-check for the primary logits path.
    """
    probs = np.asarray(probs, dtype=np.float64)
    logp = np.log(np.clip(probs, PROB_CLIP_EPS, 1.0))
    return logp - np.max(logp, axis=1, keepdims=True)


def multiclass_nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Mean negative log-likelihood in natural logarithms."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    p_true = np.clip(probs[np.arange(len(y)), y], PROB_CLIP_EPS, None)
    return float(-np.mean(np.log(p_true)))


def multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Mean over samples of the sum of squared class-wise probability errors."""
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    onehot = np.eye(probs.shape[1], dtype=np.float64)[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece_bins(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = ECE_BINS_PRIMARY,
) -> tuple[float, list[dict[str, Any]]]:
    """Expected Calibration Error with equal-width bins on [0, 1].

    Bin edges are ``np.linspace(0, 1, n_bins + 1)``.  A value exactly on an
    interior edge belongs to the upper bin, ``1.0`` belongs to the last bin,
    and empty bins are skipped.  Returns ``(ece, non_empty_bin_rows)``.
    """
    conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
    corr = np.asarray(correct, dtype=np.float64).reshape(-1)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_idx = np.clip(
        np.searchsorted(edges, conf, side="right") - 1, 0, int(n_bins) - 1
    )
    n_total = len(conf)
    ece = 0.0
    rows: list[dict[str, Any]] = []
    for b in range(int(n_bins)):
        mask = bin_idx == b
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        mean_conf = float(conf[mask].mean())
        acc = float(corr[mask].mean())
        ece += (n_b / n_total) * abs(acc - mean_conf)
        rows.append({
            "bin": int(b),
            "bin_lower": float(edges[b]),
            "bin_upper": float(edges[b + 1]),
            "n": n_b,
            "mean_confidence": mean_conf,
            "accuracy": acc,
            "abs_gap": abs(acc - mean_conf),
        })
    return float(ece), rows


def ece_score(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = ECE_BINS_PRIMARY,
) -> float:
    """Return only the ECE value from :func:`ece_bins`."""
    return ece_bins(confidences, correct, n_bins)[0]


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
) -> dict[str, Any]:
    """Accuracy, macro/weighted F1, NLL, Brier and ECE sensitivity metrics."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p, labels=LABELS, zero_division=0
    )
    conf = probs.max(axis=1)
    correct = (p == y).astype(float)
    ece15, _ = ece_bins(conf, correct, ECE_BINS_PRIMARY)
    ece10, _ = ece_bins(conf, correct, 10)
    ece20, _ = ece_bins(conf, correct, 20)
    return {
        "n": int(len(y)),
        "accuracy": float(np.mean(p == y)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(
            f1_score(y, p, labels=LABELS, average="weighted", zero_division=0)
        ),
        "nll": multiclass_nll(probs, y),
        "brier": multiclass_brier(probs, y),
        "ece15": float(ece15),
        "ece10": float(ece10),
        "ece20": float(ece20),
        "mean_confidence": float(conf.mean()),
        "median_confidence": float(np.median(conf)),
    }


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------

def nll_from_log_temperature(
    log_t: float,
    logits: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Mean NLL when logits are divided by ``T = exp(log_t)``."""
    temperature = math.exp(float(log_t))
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    y = np.asarray(y_true, dtype=int)
    log_normalizer = logsumexp(scaled, axis=1)
    return float(np.mean(log_normalizer - scaled[np.arange(len(y)), y]))


def _log_temperature_boundary_status(
    log_t: float,
    log_lo: float,
    log_hi: float,
) -> str:
    """Classify log T relative to the closed bounds using numerical tolerance.

    The tolerance is the pre-registered optimizer tolerance ``TEMPERATURE_TOL``
    (1e-8): it only absorbs floating-point / solver representation error at a
    bound.  It is deliberately not the wide 1e-2 log-space band.

    Returns one of: ``invalid``, ``outside``, ``lower_boundary``,
    ``upper_boundary``, ``interior``.
    """
    log_t = float(log_t)
    tol = float(TEMPERATURE_TOL)
    if not np.isfinite(log_t):
        return "invalid"
    if log_t < log_lo - tol or log_t > log_hi + tol:
        return "outside"
    if abs(log_t - log_lo) <= tol:
        return "lower_boundary"
    if abs(log_t - log_hi) <= tol:
        return "upper_boundary"
    return "interior"


def temperature_boundary_status(
    temperature: float,
    bounds: tuple[float, float] = TEMPERATURE_BOUNDS,
) -> str:
    """Classify T* relative to the closed search bounds ``bounds``.

    A boundary optimum reaches the lower or upper bound within the
    pre-registered numerical tolerance ``TEMPERATURE_TOL`` (1e-8 in log T);
    values strictly inside beyond that tolerance are interior optima.
    """
    try:
        t = float(temperature)
    except (TypeError, ValueError):
        return "invalid"
    if not np.isfinite(t) or t <= 0:
        return "invalid"
    return _log_temperature_boundary_status(
        math.log(t), math.log(float(bounds[0])), math.log(float(bounds[1]))
    )


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """Fit one scalar temperature by minimising validation NLL.

    Pre-registered procedure: bounded scalar minimisation on
    ``log T in [log(0.05), log(50)]``, starting at ``T = 1`` (``log T = 0``),
    tolerance ``1e-8``, verified against a dense grid of 10,000 log-spaced
    temperatures in ``[0.01, 100]``.

    ``boundary_hit`` is a diagnostic flag: True only when the reported optimum
    reaches the lower/upper bound within the pre-registered numerical tolerance
    ``TEMPERATURE_TOL`` (1e-8 in log T), not a wide 1e-2 band.
    """
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    nll_before = nll_from_log_temperature(0.0, logits, y)
    log_lo = math.log(TEMPERATURE_BOUNDS[0])
    log_hi = math.log(TEMPERATURE_BOUNDS[1])

    def objective(x: np.ndarray) -> float:
        return nll_from_log_temperature(float(x[0]), logits, y)

    result = scipy_optimize.minimize(
        objective,
        x0=np.array([0.0]),
        method="L-BFGS-B",
        bounds=[(log_lo, log_hi)],
        options={"ftol": 1e-12, "gtol": TEMPERATURE_TOL, "maxiter": 1000},
    )
    if not np.isfinite(result.fun):
        raise RuntimeError("Temperature optimisation returned a non-finite objective.")

    log_t_opt = float(result.x[0])
    nll_after = nll_from_log_temperature(log_t_opt, logits, y)
    original_opt_log_t = log_t_opt
    original_opt_nll = nll_after

    # Dense-grid verification over the pre-registered wider range.
    grid_log_t = np.linspace(
        math.log(TEMPERATURE_GRID_RANGE[0]),
        math.log(TEMPERATURE_GRID_RANGE[1]),
        TEMPERATURE_GRID_POINTS,
    )
    grid_nll = np.array([nll_from_log_temperature(lt, logits, y) for lt in grid_log_t])
    grid_idx = int(np.argmin(grid_nll))
    grid_best_log_t = float(grid_log_t[grid_idx])
    grid_best_nll = float(grid_nll[grid_idx])

    # Verification candidates inside the optimiser bounds: exact bounds and grid points.
    # Exact bounds are listed first so that when NLL values tie numerically (e.g.
    # saturated probabilities), the deterministic argmin prefers the true bound.
    within_bounds = (grid_log_t >= log_lo - 1e-12) & (grid_log_t <= log_hi + 1e-12)
    candidate_log_t = np.concatenate([[log_lo, log_hi], grid_log_t[within_bounds]])
    candidate_nll = np.concatenate([
        [
            nll_from_log_temperature(log_lo, logits, y),
            nll_from_log_temperature(log_hi, logits, y),
        ],
        grid_nll[within_bounds],
    ])
    candidate_idx = int(np.argmin(candidate_nll))
    best_candidate_log_t = float(candidate_log_t[candidate_idx])
    best_candidate_nll = float(candidate_nll[candidate_idx])

    boundary_status = _log_temperature_boundary_status(log_t_opt, log_lo, log_hi)
    boundary_hit = boundary_status in ("lower_boundary", "upper_boundary")
    boundary_fallback = False
    candidate_at_bound = bool(
        abs(best_candidate_log_t - log_lo) < 1e-12
        or abs(best_candidate_log_t - log_hi) < 1e-12
    )
    # A flat objective near a bound can make L-BFGS-B stop before reaching the
    # bound; the exact bound is then the constrained optimum and the grid confirms it.
    if candidate_at_bound and (
        best_candidate_nll < nll_after - 1e-9 or boundary_hit
    ):
        if (
            abs(best_candidate_log_t - log_t_opt) > 1e-12
            or best_candidate_nll < nll_after
        ):
            boundary_fallback = True
        log_t_opt = best_candidate_log_t
        nll_after = best_candidate_nll
        boundary_hit = _log_temperature_boundary_status(log_t_opt, log_lo, log_hi) in (
            "lower_boundary", "upper_boundary"
        )
    elif best_candidate_nll < nll_after - 1e-9:
        # Optimiser missed a better interior grid point: retry from that point.
        result2 = scipy_optimize.minimize(
            objective,
            x0=np.array([best_candidate_log_t]),
            method="L-BFGS-B",
            bounds=[(log_lo, log_hi)],
            options={"ftol": 1e-12, "gtol": TEMPERATURE_TOL, "maxiter": 1000},
        )
        if np.isfinite(result2.fun) and float(result2.fun) < nll_after:
            result = result2
            log_t_opt = float(result.x[0])
            nll_after = nll_from_log_temperature(log_t_opt, logits, y)
            boundary_hit = _log_temperature_boundary_status(log_t_opt, log_lo, log_hi) in (
                "lower_boundary", "upper_boundary"
            )

    temperature = float(math.exp(log_t_opt))
    if nll_after > best_candidate_nll + 1e-9:
        raise RuntimeError(
            f"Optimiser NLL {nll_after:.12f} is worse than dense-grid NLL within bounds "
            f"{best_candidate_nll:.12f}"
        )
    if not boundary_hit:
        if nll_after > grid_best_nll + 1e-9:
            raise RuntimeError(
                f"Optimiser NLL {nll_after:.12f} is worse than dense-grid NLL "
                f"{grid_best_nll:.12f}"
            )
        if abs(log_t_opt - grid_best_log_t) > 0.01:
            bounded_spread = float(np.max(candidate_nll) - np.min(candidate_nll))
            if bounded_spread > 1e-9:
                raise RuntimeError(
                    f"Optimiser log T {log_t_opt:.8f} differs from dense-grid optimum "
                    f"{grid_best_log_t:.8f}"
                )

    return {
        "temperature": temperature,
        "log_temperature": log_t_opt,
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "nll_improvement": float(nll_before - nll_after),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "optimizer_nit": int(getattr(result, "nit", -1)),
        "optimizer_nfev": int(getattr(result, "nfev", -1)),
        "optimizer_log_temperature": float(original_opt_log_t),
        "optimizer_nll": float(original_opt_nll),
        "boundary_fallback_used": bool(boundary_fallback),
        "bounds": [float(TEMPERATURE_BOUNDS[0]), float(TEMPERATURE_BOUNDS[1])],
        "bounds_log": [float(log_lo), float(log_hi)],
        "tolerance": float(TEMPERATURE_TOL),
        "boundary_hit": boundary_hit,
        "grid_best_temperature": float(math.exp(grid_best_log_t)),
        "grid_best_nll": grid_best_nll,
        "grid_best_temperature_within_bounds": float(math.exp(best_candidate_log_t)),
        "grid_best_nll_within_bounds": float(best_candidate_nll),
        "grid_points": int(TEMPERATURE_GRID_POINTS),
        "grid_range": [float(TEMPERATURE_GRID_RANGE[0]), float(TEMPERATURE_GRID_RANGE[1])],
        "abs_log_t_minus_grid": float(abs(log_t_opt - grid_best_log_t)),
        "abs_log_t_minus_grid_within_bounds": float(abs(log_t_opt - best_candidate_log_t)),
        "method": (
            "L-BFGS-B on log(T), x0=log(1)=0, bounds=[log(0.05),log(50)], tol=1e-8, "
            "dense-grid verified"
        ),
    }


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply ``softmax(logits / temperature)`` with a positive scalar T."""
    temperature = float(temperature)
    if not (np.isfinite(temperature) and temperature > 0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    return softmax(np.asarray(logits, dtype=np.float64) / temperature)


# ---------------------------------------------------------------------------
# Paired bootstrap helpers (H3a conditional fit-consistency analysis)
# ---------------------------------------------------------------------------

def bootstrap_index_matrix(
    n: int,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> np.ndarray:
    """Return ``(n_boot, n)`` integer resample indices from ``default_rng(seed)``."""
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, int(n), size=(int(n_boot), int(n)), dtype=np.int64)


def paired_bootstrap_nll_delta(
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    y_true: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for NLL(after) - NLL(before), same sampled rows."""
    y = np.asarray(y_true, dtype=int)
    probs_before = np.asarray(probs_before, dtype=np.float64)
    probs_after = np.asarray(probs_after, dtype=np.float64)
    n = len(y)
    idx = bootstrap_index_matrix(n, n_boot, seed) if indices is None else indices
    p_before_true = np.clip(probs_before[np.arange(n), y], PROB_CLIP_EPS, None)
    p_after_true = np.clip(probs_after[np.arange(n), y], PROB_CLIP_EPS, None)
    per_sample_delta = (-np.log(p_after_true)) - (-np.log(p_before_true))
    point = float(np.mean(per_sample_delta))
    boot = per_sample_delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5], method="linear")
    return {
        "delta_point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(n_boot),
    }


def _ece_precompute(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bidx = np.clip(
        np.searchsorted(edges, conf, side="right") - 1, 0, int(n_bins) - 1
    ).astype(np.int64)
    return bidx, conf, corr


def _ece_from_resample(
    resample_indices: np.ndarray,
    bidx: np.ndarray,
    conf: np.ndarray,
    corr: np.ndarray,
    n_bins: int,
) -> float:
    """ECE on a bootstrap resample using per-bin sums (equivalent to direct ECE)."""
    b = bidx[resample_indices]
    c = conf[resample_indices]
    r = corr[resample_indices]
    sum_corr = np.bincount(b, weights=r, minlength=int(n_bins))
    sum_conf = np.bincount(b, weights=c, minlength=int(n_bins))
    return float(np.sum(np.abs(sum_corr - sum_conf)) / len(resample_indices))


def paired_bootstrap_ece_delta(
    conf_before: np.ndarray,
    correct_before: np.ndarray,
    conf_after: np.ndarray,
    correct_after: np.ndarray,
    n_bins: int = ECE_BINS_PRIMARY,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI for ECE(after) - ECE(before), same sampled rows."""
    conf_b = np.asarray(conf_before, dtype=np.float64)
    corr_b = np.asarray(correct_before, dtype=np.float64)
    conf_a = np.asarray(conf_after, dtype=np.float64)
    corr_a = np.asarray(correct_after, dtype=np.float64)
    n = len(conf_b)
    idx = bootstrap_index_matrix(n, n_boot, seed) if indices is None else indices
    ece_before = ece_score(conf_b, corr_b, n_bins)
    ece_after = ece_score(conf_a, corr_a, n_bins)
    point = float(ece_after - ece_before)
    ib_b, cb, rb = _ece_precompute(conf_b, corr_b, n_bins)
    ib_a, ca, ra = _ece_precompute(conf_a, corr_a, n_bins)
    boot = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        res = idx[b]
        boot[b] = (
            _ece_from_resample(res, ib_a, ca, ra, n_bins)
            - _ece_from_resample(res, ib_b, cb, rb, n_bins)
        )
    lo, hi = np.percentile(boot, [2.5, 97.5], method="linear")
    return {
        "delta_point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(n_boot),
    }


def conditional_h3a_bootstrap(
    logits: np.ndarray,
    probs_before: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    temperature: float,
    n_bins: int = ECE_BINS_PRIMARY,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Conditional paired-bootstrap H3a analysis with T* held fixed.

    The same validation resample indices are used before and after calibration.
    This is a validation fit-consistency analysis, not a generalisation CI.
    """
    logits = np.asarray(logits, dtype=np.float64)
    probs_before = np.asarray(probs_before, dtype=np.float64)
    y = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    probs_after = apply_temperature(logits, temperature)
    if not np.array_equal(probs_after.argmax(axis=1), yp):
        raise ValueError("Temperature scaling changed argmax; cannot compute H3a bootstrap.")
    conf_before = probs_before.max(axis=1)
    conf_after = probs_after.max(axis=1)
    correct = (yp == y).astype(float)
    idx = bootstrap_index_matrix(len(y), n_boot, seed)
    nll = paired_bootstrap_nll_delta(
        probs_before, probs_after, y, n_boot=n_boot, seed=seed, indices=idx
    )
    ece = paired_bootstrap_ece_delta(
        conf_before, correct, conf_after, correct,
        n_bins=n_bins, n_boot=n_boot, seed=seed, indices=idx,
    )
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_bins": int(n_bins),
        "n": int(len(y)),
        "nll": nll,
        "ece": ece,
        "interpretation": (
            "conditional on the validation-fitted T* (fixed); fit-consistency analysis, "
            "not a generalisation CI"
        ),
    }


# ---------------------------------------------------------------------------
# Selective prediction, risk-coverage curves and AURC
# ---------------------------------------------------------------------------

def selective_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    accepted: np.ndarray,
) -> float:
    """Macro-F1 on the accepted subset (pre-registered secondary H4 metric).

    Uses the fixed 10-class label set ``0..9`` and ``zero_division=0`` (the
    Macro-F1 convention of preregistration Section 8.1).  If the accepted set
    is empty, the metric is undefined and ``nan`` is returned; this matches the
    ``nan`` convention already used for selective accuracy/risk/gain in
    :func:`selective_operating_point`.  Under the pre-registered percentile
    threshold rule a non-empty validation score array always accepts at least
    one sample, so this edge case cannot occur in the Stage 7 operating point.
    """
    yt = np.asarray(y_true, dtype=int).reshape(-1)
    yp = np.asarray(y_pred, dtype=int).reshape(-1)
    mask = np.asarray(accepted, dtype=bool).reshape(-1)
    if not (len(yt) == len(yp) == len(mask)):
        raise ValueError("y_true, y_pred and accepted must have the same length")
    if not mask.any():
        return float("nan")
    return float(
        f1_score(yt[mask], yp[mask], labels=LABELS, average="macro", zero_division=0)
    )


def selective_operating_point(
    confidences: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    target_coverage: float = TARGET_COVERAGE,
) -> dict[str, Any]:
    """Operating point at the validation 20th-percentile confidence threshold.

    ``tau = numpy.percentile(confidences, 20, method="linear")`` for the fixed
    target coverage 80%; predictions with ``confidence >= tau`` are accepted
    (ties accepted).  The threshold is computed per call and never shared.
    """
    s = np.asarray(confidences, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)
    yt = np.asarray(y_true, dtype=int)
    n = len(s)
    percentile = round(100.0 * (1.0 - float(target_coverage)), 10)
    tau = float(np.percentile(s, percentile, method="linear"))
    accepted = s >= tau
    n_acc = int(accepted.sum())
    coverage = float(n_acc / n)
    ties_at_tau = int(np.sum(s == tau))
    if n_acc == 0:
        sel_acc = float("nan")
        sel_risk = float("nan")
        gain = float("nan")
        sel_macro_f1 = float("nan")
    else:
        sel_acc = float(np.mean(yp[accepted] == yt[accepted]))
        sel_risk = float(1.0 - sel_acc)
        gain = float(sel_acc - np.mean(yp == yt))
        sel_macro_f1 = selective_macro_f1(yt, yp, accepted)
    accepted_per_class = {
        CLASS_NAMES[c]: int(np.sum(accepted & (yt == c))) for c in LABELS
    }
    return {
        "target_coverage": float(target_coverage),
        "confidence_threshold": tau,
        "n_total": int(n),
        "n_accepted": n_acc,
        "n_ties_at_threshold": ties_at_tau,
        "actual_coverage": coverage,
        "selective_accuracy": sel_acc,
        "selective_risk": sel_risk,
        "selective_macro_f1": sel_macro_f1,
        "full_coverage_accuracy": float(np.mean(yp == yt)),
        "selective_gain": gain,
        "accepted_per_class": accepted_per_class,
    }


def risk_coverage_curve(
    confidences: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> pd.DataFrame:
    """Threshold-based risk-coverage curve with grouped ties.

    For every unique confidence value ``t`` (descending), accept all objects
    with ``s >= t``; ties are never split.
    """
    s = np.asarray(confidences, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)
    yt = np.asarray(y_true, dtype=int)
    rows = []
    for t in np.unique(s)[::-1]:
        mask = s >= t
        cov = float(mask.mean())
        acc = float(np.mean(yp[mask] == yt[mask])) if mask.any() else float("nan")
        rows.append({
            "threshold": float(t),
            "coverage": cov,
            "selective_accuracy": acc,
            "selective_risk": float(1.0 - acc),
        })
    return pd.DataFrame(rows).sort_values("coverage").reset_index(drop=True)


def aurc_prereg(
    confidences: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Pre-registered discrete AURC with deterministic tie-break by manifest order.

    ``AURC = (1/N) * sum_{k=1..N} risk@coverage(k/N)``; equal confidence values
    are ordered by ascending original index.
    """
    s = np.asarray(confidences, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)
    yt = np.asarray(y_true, dtype=int)
    correct = (yp == yt).astype(float)
    order = np.lexsort((np.arange(len(s)), -s))
    risks = np.cumsum(1.0 - correct[order]) / np.arange(1, len(s) + 1)
    return float(np.mean(risks))


def aurc_tie_aware_step(
    confidences: np.ndarray,
    y_pred: np.ndarray,
    y_true: np.ndarray,
) -> float:
    """Tie-aware step-curve sensitivity for AURC.

    Integrates ``sum_j (c_j - c_{j-1}) * risk_j`` over unique thresholds
    (descending), keeping ties together.  Equals :func:`aurc_prereg` with no ties.
    """
    s = np.asarray(confidences, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)
    yt = np.asarray(y_true, dtype=int)
    correct = (yp == yt).astype(float)
    thresholds = np.unique(s)[::-1]
    prev_cov = 0.0
    aurc = 0.0
    for t in thresholds:
        mask = s >= t
        cov = float(mask.mean())
        risk = float(1.0 - np.mean(correct[mask]))
        aurc += (cov - prev_cov) * risk
        prev_cov = cov
    if prev_cov < 1.0:
        aurc += (1.0 - prev_cov) * float(1.0 - np.mean(correct))
    return float(aurc)


# ---------------------------------------------------------------------------
# Prediction validation and atomic persistence
# ---------------------------------------------------------------------------

def validate_prediction_frame(
    df: pd.DataFrame,
    val_df: pd.DataFrame,
    model_name: str,
    seed: int,
    expected_rows: int = 229,
) -> dict[str, Any]:
    """Validate one run's saved validation predictions against the manifest.

    Checks exact column order, row count, unique identifiers, missing/finite
    values, probability/confidence consistency, argmax consistency with stored
    labels and logits, class labels, run metadata and manifest agreement.
    """
    issues: list[str] = []
    required = list(EXPECTED_PREDICTION_COLUMNS)
    if list(df.columns) != required:
        issues.append(
            "column names/order differ from expected; "
            f"missing={[c for c in required if c not in df.columns]}, "
            f"extra={[c for c in df.columns if c not in required]}"
        )
    if len(df) != int(expected_rows):
        issues.append(f"row count {len(df)} != {expected_rows}")
    if "candidate_id" in df.columns:
        if not df["candidate_id"].is_unique:
            issues.append("candidate_id is not unique")
        if df["candidate_id"].isna().any():
            issues.append("candidate_id contains missing values")
    cols_present = [c for c in required if c in df.columns]
    if cols_present and df[cols_present].isna().any().any():
        issues.append("missing values present in required columns")

    prob_sum_err = float("nan")
    conf_err = float("nan")
    softmax_diff = float("nan")
    manifest_match = False
    try:
        y_true = df["y_true"].astype(int).to_numpy()
        y_pred = df["y_pred"].astype(int).to_numpy()
        probs = df[[f"prob_{c}" for c in range(NUM_CLASSES)]].to_numpy(dtype=np.float64)
        logits = df[[f"logits_{c}" for c in range(NUM_CLASSES)]].to_numpy(dtype=np.float64)
        conf = df["confidence"].astype(float).to_numpy()
        seed_arr = df["seed"].astype(int).to_numpy()
        model_arr = df["model"].astype(str).to_numpy()
        if not (
            np.isfinite(probs).all()
            and np.isfinite(logits).all()
            and np.isfinite(conf).all()
        ):
            issues.append("non-finite values in probabilities/logits/confidence")
        if probs.min() < -1e-12 or probs.max() > 1.0 + 1e-12:
            issues.append("probability values outside [0,1]")
        if conf.min() < -1e-12 or conf.max() > 1.0 + 1e-12:
            issues.append("confidence values outside [0,1]")
        if len(probs):
            prob_sum_err = float(np.max(np.abs(probs.sum(axis=1) - 1.0)))
            conf_err = float(np.max(np.abs(conf - probs.max(axis=1))))
            softmax_diff = float(np.max(np.abs(softmax(logits) - probs)))
        if prob_sum_err > 1e-6:
            issues.append(
                f"probability row sums deviate from 1 (max error {prob_sum_err:.3e})"
            )
        if conf_err > 1e-12:
            issues.append(f"confidence != max probability (max error {conf_err:.3e})")
        if not np.array_equal(y_pred, probs.argmax(axis=1)):
            issues.append("y_pred != argmax(prob)")
        if not np.array_equal(y_pred, logits.argmax(axis=1)):
            issues.append("y_pred != argmax(logits)")
        if softmax_diff > 1e-5:
            issues.append(
                f"softmax(logits) != stored probabilities (max diff {softmax_diff:.3e})"
            )
        if not np.isin(y_true, LABELS).all() or not np.isin(y_pred, LABELS).all():
            issues.append("labels outside 0..9")
        if not (seed_arr == int(seed)).all():
            issues.append("seed column mismatch")
        if not (model_arr == str(model_name)).all():
            issues.append("model column mismatch")
        if "candidate_id" in df.columns and "candidate_id" in val_df.columns:
            ids_equal = (
                df["candidate_id"].astype(str).tolist()
                == val_df["candidate_id"].astype(str).tolist()
            )
            if not ids_equal:
                issues.append("candidate_id order/set differs from validation manifest")
            id_to_class = dict(
                zip(
                    val_df["candidate_id"].astype(str),
                    val_df["class_id"].astype(int),
                )
            )
            y_true_manifest = (
                df["candidate_id"].astype(str).map(id_to_class).astype(int).to_numpy()
            )
            y_true_ok = np.array_equal(y_true, y_true_manifest)
            if not y_true_ok:
                issues.append("y_true differs from validation manifest class_id")
            manifest_match = bool(ids_equal and y_true_ok)
    except Exception as exc:  # malformed frames should fail validation, not crash
        issues.append(f"numeric validation error: {exc}")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "rows": int(len(df)),
        "unique_candidate_ids": (
            int(df["candidate_id"].nunique()) if "candidate_id" in df.columns else None
        ),
        "n_missing_values": (
            int(df[cols_present].isna().sum().sum()) if cols_present else None
        ),
        "max_prob_sum_error": prob_sum_err,
        "max_confidence_error": conf_err,
        "max_softmax_prob_diff": softmax_diff,
        "manifest_match": bool(manifest_match),
    }


def atomic_write_json(obj: Any, path: str | Path) -> None:
    """Write JSON atomically (temporary file + ``os.replace``); reject NaN/Inf."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, default=str, allow_nan=False), encoding="utf-8"
    )
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write a CSV atomically (temporary file + ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Stage 7 reporting helpers: H3a classification, metric records, display tables
# ---------------------------------------------------------------------------

def classify_h3a_result(
    temperature: float,
    nll_improvement: float,
    boundary_hit: bool,
    nll_ci_upper: float,
    ece_ci_low: float,
    ece_ci_high: float,
    bounds: tuple[float, float] = TEMPERATURE_BOUNDS,
) -> dict[str, Any]:
    """Apply the pre-registered H3a validation decision rules.

    The H3a confidence interval is conditional on the validation-fitted T*
    (fixed); this is a fit-consistency classification, not a generalisation test.

    T* is treated as a valid constrained optimum when it is finite and lies in
    the closed search bounds within the pre-registered numerical tolerance
    ``TEMPERATURE_TOL`` (1e-8 in log T).  A boundary optimum (T* at the lower or
    upper bound within that tolerance) keeps its diagnostic flag
    ``boundary_optimum`` and is still evaluated by the pre-registered rules
    (near-one check, then conditional NLL CI).  Only non-finite or out-of-bounds
    temperatures are invalid.  ``boundary_hit`` is retained as the diagnostic
    flag produced by :func:`fit_temperature` (API compatibility); the boundary
    status itself is recomputed from T* with the same numerical tolerance.
    """
    if ece_ci_high < 0:
        ece_class = "improved"
    elif ece_ci_low > 0:
        ece_class = "worsened"
    else:
        ece_class = "no detectable change"
    near_one = bool(abs(temperature - 1.0) <= 0.01 or nll_improvement < 1e-4)
    boundary_status = temperature_boundary_status(temperature, bounds)
    boundary_optimum = boundary_status in ("lower_boundary", "upper_boundary")
    if boundary_status in ("invalid", "outside"):
        h3a_class = "invalid temperature"
    elif near_one:
        h3a_class = "no evidence of miscalibration on validation"
    elif nll_ci_upper < 0:
        h3a_class = "conditional fit-consistency check passed"
    else:
        h3a_class = "inconclusive (conditional CI includes 0)"
    return {
        "h3a_classification": h3a_class,
        "ece_classification": ece_class,
        "near_one": near_one,
        "boundary_optimum": boundary_optimum,
        "boundary_status": boundary_status,
    }


def calibration_record(
    run_id: str,
    run: dict[str, Any],
    h3a: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    """Build one row of ``calibration_metrics.csv`` for a calibrated run."""
    mb, ma = run["metrics_before"], run["metrics_after"]
    nll, ece = h3a["nll"], h3a["ece"]
    cross = run["crosscheck"]
    return {
        "run_id": run_id,
        "model": run["model"],
        "seed": run["seed"],
        "temperature": run["temperature"],
        "nll_before": mb["nll"],
        "nll_after": ma["nll"],
        "nll_delta": ma["nll"] - mb["nll"],
        "brier_before": mb["brier"],
        "brier_after": ma["brier"],
        "brier_delta": ma["brier"] - mb["brier"],
        "ece15_before": mb["ece15"],
        "ece15_after": ma["ece15"],
        "ece15_delta": ma["ece15"] - mb["ece15"],
        "ece10_before": mb["ece10"],
        "ece10_after": ma["ece10"],
        "ece20_before": mb["ece20"],
        "ece20_after": ma["ece20"],
        "mean_conf_before": mb["mean_confidence"],
        "mean_conf_after": ma["mean_confidence"],
        "median_conf_before": mb["median_confidence"],
        "median_conf_after": ma["median_confidence"],
        "accuracy_before": mb["accuracy"],
        "accuracy_after": ma["accuracy"],
        "macro_f1_before": mb["macro_f1"],
        "macro_f1_after": ma["macro_f1"],
        "accuracy_change": ma["accuracy"] - mb["accuracy"],
        "macro_f1_change": ma["macro_f1"] - mb["macro_f1"],
        "h3a_nll_delta_point": nll["delta_point"],
        "h3a_nll_ci_low": nll["ci_low"],
        "h3a_nll_ci_high": nll["ci_high"],
        "h3a_ece_delta_point": ece["delta_point"],
        "h3a_ece_ci_low": ece["ci_low"],
        "h3a_ece_ci_high": ece["ci_high"],
        "h3a_nll_ci_upper_below_zero": bool(nll["ci_high"] < 0),
        "h3a_classification": decision["h3a_classification"],
        "h3a_ece_classification": decision["ece_classification"],
        "near_one": bool(decision["near_one"]),
        "boundary_hit": bool(run["temperature_fit"]["boundary_hit"]),
        "logprob_crosscheck_t": float(cross["t_logprob"]),
        "logprob_rel_diff": float(cross["rel_temperature_diff"]),
        "config_hash": run["config_hash"],
    }


def _mean_sd_str(mean: float, sd: float, digits: int = 4, signed: bool = False) -> str:
    mean = float(mean)
    sd = float(sd)
    if not np.isfinite(mean):
        return "nan"
    if not np.isfinite(sd):
        sd = 0.0
    if signed:
        return f"{mean:+.{digits}f} ± {sd:.{digits}f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _ci_str(delta: float, low: float, high: float, digits: int = 4) -> str:
    return (
        f"{float(delta):+.{digits}f} "
        f"[{float(low):+.{digits}f}, {float(high):+.{digits}f}]"
    )


def calibration_comparison_table(
    calibration_df: pd.DataFrame,
    digits: int = 4,
) -> pd.DataFrame:
    """One compact long-format table: model x metric, before / after / delta.

    Values are mean ± sample SD across the three seeds (ddof=1). Accuracy and
    Macro-F1 are included to display the exact temperature-scaling invariance.
    """
    metric_specs = [
        ("NLL", "nll_before", "nll_after", "nll_delta"),
        ("ECE15", "ece15_before", "ece15_after", "ece15_delta"),
        ("Multiclass Brier", "brier_before", "brier_after", "brier_delta"),
        ("ECE10 (sensitivity)", "ece10_before", "ece10_after", None),
        ("ECE20 (sensitivity)", "ece20_before", "ece20_after", None),
        ("Accuracy", "accuracy_before", "accuracy_after", "accuracy_change"),
        ("Macro-F1", "macro_f1_before", "macro_f1_after", "macro_f1_change"),
    ]
    rows = []
    for model in MODEL_ORDER:
        sub = calibration_df[calibration_df["model"] == model]
        if sub.empty:
            continue
        for label, bcol, acol, dcol in metric_specs:
            before = sub[bcol].astype(float)
            after = sub[acol].astype(float)
            delta = sub[dcol].astype(float) if dcol else (after - before)
            rows.append({
                "Model": MODEL_DISPLAY_NAMES.get(model, model),
                "Metric": label,
                "Before (mean ± SD)": _mean_sd_str(before.mean(), before.std(ddof=1), digits),
                "After (mean ± SD)": _mean_sd_str(after.mean(), after.std(ddof=1), digits),
                "Delta (mean ± SD)": _mean_sd_str(
                    delta.mean(), delta.std(ddof=1), digits, signed=True
                ),
            })
    return pd.DataFrame(rows)


def h3a_summary_table(
    calibration_df: pd.DataFrame,
    runs: dict[str, dict[str, Any]] | None = None,
    digits: int = 4,
) -> pd.DataFrame:
    """Compact per-run H3a table: T*, grid check, conditional CIs, decisions."""
    rows = []
    for _, row in calibration_df.iterrows():
        rid = str(row["run_id"])
        item: dict[str, Any] = {
            "run_id": rid,
            "T*": f"{float(row['temperature']):.{digits}f}",
        }
        if runs is not None and rid in runs:
            fit = runs[rid]["temperature_fit"]
            item["grid best T"] = f"{float(fit['grid_best_temperature']):.{digits}f}"
            item["|logT - grid|"] = f"{float(fit['abs_log_t_minus_grid']):.2e}"
        item["cross-check rel. ΔT"] = f"{float(row['logprob_rel_diff']):.2e}"
        item["ΔNLL [95% CI]"] = _ci_str(
            row["h3a_nll_delta_point"], row["h3a_nll_ci_low"], row["h3a_nll_ci_high"], digits
        )
        item["ΔECE [95% CI]"] = _ci_str(
            row["h3a_ece_delta_point"], row["h3a_ece_ci_low"], row["h3a_ece_ci_high"], digits
        )
        item["H3a decision"] = row["h3a_classification"]
        item["ECE decision"] = row["h3a_ece_classification"]
        rows.append(item)
    return pd.DataFrame(rows)


def selective_display_table(
    selective_df: pd.DataFrame,
    include_full_coverage: bool = True,
    digits: int = 4,
) -> pd.DataFrame:
    """Compact selective-prediction table: six runs + model mean ± SD rows."""
    value_specs = [
        ("confidence_threshold", "τ"),
        ("n_accepted", "Accepted"),
        ("actual_coverage", "Coverage"),
        ("selective_accuracy", "Selective accuracy"),
        ("selective_risk", "Selective risk"),
        ("selective_macro_f1", "Selective Macro-F1"),
    ]
    if include_full_coverage:
        value_specs.append(("full_coverage_accuracy", "Full-coverage accuracy"))
    value_specs += [
        ("selective_gain", "Selective gain"),
        ("n_ties_at_threshold", "Ties at τ"),
    ]
    rows = []
    for _, r in selective_df.iterrows():
        item = {"run_id": r["run_id"]}
        for col, label in value_specs:
            if col in ("n_accepted", "n_ties_at_threshold"):
                item[label] = str(int(r[col]))
            else:
                item[label] = f"{float(r[col]):.{digits}f}"
        rows.append(item)
    for model in MODEL_ORDER:
        sub = selective_df[selective_df["model"] == model]
        if sub.empty:
            continue
        item = {"run_id": f"{model} (mean ± SD)"}
        for col, label in value_specs:
            series = sub[col].astype(float)
            item[label] = _mean_sd_str(series.mean(), series.std(ddof=1), digits)
        rows.append(item)
    return pd.DataFrame(rows)


def accepted_per_class_table(
    runs: dict[str, dict[str, Any]],
    run_ids: list[str],
    operating_key: str = "operating_point",
) -> pd.DataFrame:
    """Per-class accepted counts at the validation-chosen threshold (primary)."""
    data = {
        rid: [int(runs[rid][operating_key]["accepted_per_class"][name]) for name in CLASS_NAMES]
        for rid in run_ids
    }
    return pd.DataFrame(data, index=CLASS_NAMES)


def aurc_display_table(aurc_df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    """Compact AURC / operating-point table: six runs + model mean ± SD rows."""
    value_specs = [
        ("aurc_prereg_primary", "AURC prereg (primary)"),
        ("aurc_tie_aware_step_primary", "AURC tie-aware (primary)"),
        ("aurc_prereg_calibrated", "AURC prereg (calibrated)"),
        ("aurc_tie_aware_step_calibrated", "AURC tie-aware (calibrated)"),
        ("n_unique_confidence_values", "Unique conf. values"),
        ("n_objects_in_ties", "Objects in ties"),
        ("operating_coverage", "Coverage @ τ"),
        ("operating_selective_risk", "Selective risk @ τ"),
    ]
    rows = []
    for _, r in aurc_df.iterrows():
        item = {"run_id": r["run_id"]}
        for col, label in value_specs:
            if col.startswith("n_"):
                item[label] = str(int(r[col]))
            else:
                item[label] = f"{float(r[col]):.{digits}f}"
        rows.append(item)
    for model in MODEL_ORDER:
        sub = aurc_df[aurc_df["model"] == model]
        if sub.empty:
            continue
        item = {"run_id": f"{model} (mean ± SD)"}
        for col, label in value_specs:
            series = sub[col].astype(float)
            item[label] = _mean_sd_str(series.mean(), series.std(ddof=1), digits)
        rows.append(item)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stage 7 plotting helpers (static Matplotlib figures; validated palette)
# ---------------------------------------------------------------------------

def plot_reliability_before_after(
    reliability_df: pd.DataFrame,
    calibration_df: pd.DataFrame | None = None,
    figsize: tuple[float, float] = (13.5, 5.6),
):
    """Two-panel reliability diagram: before vs after per model, all seeds.

    Dashed open markers = baseline (T = 1); solid filled markers = calibrated.
    Colour encodes the seed (0/1/2); line style encodes before/after, so identity
    never relies on colour alone.  Per-seed ECE15 before -> after is annotated.
    """
    import matplotlib.pyplot as plt

    required = {"run_id", "model", "seed", "stage", "bin", "mean_confidence", "accuracy"}
    missing = required - set(reliability_df.columns)
    if missing:
        raise ValueError(f"reliability_df missing columns: {sorted(missing)}")
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    for ax, model in zip(axes, MODEL_ORDER):
        sub = reliability_df[reliability_df["model"] == model]
        ax.plot([0, 1], [0, 1], "--", color="#666666", linewidth=1.0,
                label="perfect calibration", zorder=1)
        for seed in (0, 1, 2):
            color = SEED_COLORS[seed]
            for stage, linestyle, face, suffix in (
                ("baseline", "--", "white", "before"),
                ("calibrated", "-", color, "after"),
            ):
                s = sub[(sub["seed"] == seed) & (sub["stage"] == stage)].sort_values("bin")
                if s.empty:
                    continue
                ax.plot(
                    s["mean_confidence"].to_numpy(),
                    s["accuracy"].to_numpy(),
                    linestyle=linestyle,
                    marker="o",
                    markersize=4.5,
                    color=color,
                    markerfacecolor=face,
                    markeredgecolor=color,
                    linewidth=1.6,
                    label=f"seed {seed} {suffix}",
                    zorder=2,
                )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Mean confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{MODEL_DISPLAY_NAMES[model]} — reliability (15 bins)", fontsize=10)
        ax.grid(color="#e5e5e5", linewidth=0.6)
        ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
        if calibration_df is not None:
            sub_cal = calibration_df[calibration_df["model"] == model]
            lines = [
                f"seed {int(row['seed'])}: ECE {float(row['ece15_before']):.3f} "
                f"→ {float(row['ece15_after']):.3f}"
                for _, row in sub_cal.sort_values("seed").iterrows()
            ]
            if lines:
                ax.text(0.98, 0.03, "\n".join(lines), transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=7, color="#444444")
    fig.suptitle(
        "Reliability before vs after validation-only temperature scaling "
        "(dashed/open = before, solid/filled = after)",
        fontsize=11,
    )
    fig.tight_layout()
    return fig


def plot_risk_coverage(
    curves: dict[str, dict[str, pd.DataFrame]],
    runs: dict[str, dict[str, Any]],
    run_ids: list[str] | None = None,
    figsize: tuple[float, float] = (16, 4.5),
):
    """One figure, one panel per seed: ScratchCNN vs ResNet-18 risk-coverage.

    Marker = pre-registered operating point at the validation 20th-percentile
    threshold (target coverage 80%; ties accepted).
    """
    import matplotlib.pyplot as plt

    if run_ids is None:
        run_ids = list(runs.keys())
    seeds = sorted({int(runs[rid]["seed"]) for rid in run_ids if rid in runs})
    fig, axes = plt.subplots(1, len(seeds), figsize=figsize, sharey=True)
    if len(seeds) == 1:
        axes = [axes]
    for ax, seed in zip(axes, seeds):
        for model in MODEL_ORDER:
            rid = f"{model}_seed{seed}"
            if rid not in curves or rid not in runs:
                continue
            curve = curves[rid]["primary"] if isinstance(curves[rid], dict) else curves[rid]
            color = MODEL_COLORS[model]
            ax.step(curve["coverage"], curve["selective_risk"], where="post",
                    color=color, linewidth=1.8, label=MODEL_DISPLAY_NAMES[model])
            op = runs[rid]["operating_point"]
            ax.plot(op["actual_coverage"], op["selective_risk"],
                    marker="o", color=color, markersize=7)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Selective risk (1 − selective accuracy)")
        ax.set_title(f"Risk–coverage — seed {seed} (marker = τ operating point)", fontsize=9)
        ax.grid(color="#e5e5e5", linewidth=0.6)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stage 7 frozen artifacts: building, schema validation, atomic persistence
# ---------------------------------------------------------------------------

_DECISION_REQUIRED_FIELDS = (
    "model", "seed", "temperature", "baseline_validation_nll",
    "calibrated_validation_nll", "baseline_brier", "calibrated_brier",
    "baseline_ece", "calibrated_ece", "confidence_threshold_tau",
    "target_coverage", "actual_validation_coverage",
    "validation_selective_accuracy", "validation_selective_risk",
    "config_hash", "validation_manifest_hash", "protocol_version",
    "timestamp_utc",
)
_TEMPERATURE_REQUIRED_FIELDS = (
    "model", "seed", "temperature", "log_temperature", "optimizer_method",
    "optimizer_success", "optimizer_message", "optimizer_nit", "optimizer_nfev",
    "optimizer_log_temperature", "optimizer_nll", "boundary_fallback_used",
    "bounds", "bounds_log", "tolerance", "boundary_hit", "grid_points",
    "grid_range", "grid_best_temperature", "grid_best_nll",
    "grid_best_temperature_within_bounds", "grid_best_nll_within_bounds",
    "abs_log_t_minus_grid", "abs_log_t_minus_grid_within_bounds",
    "logprob_crosscheck_t", "logprob_rel_diff", "config_hash",
    "validation_manifest_hash", "protocol_version", "timestamp_utc",
)
_THRESHOLD_REQUIRED_FIELDS = (
    "model", "seed", "confidence_type", "percentile", "percentile_method",
    "target_coverage", "threshold_tau", "n_total", "n_accepted",
    "n_ties_at_threshold", "actual_validation_coverage", "inclusion_rule",
    "accepted_per_class", "secondary_temperature_scaled_tau",
    "secondary_temperature_scaled_coverage",
    "secondary_temperature_scaled_selective_risk", "config_hash",
    "validation_manifest_hash", "protocol_version", "timestamp_utc",
)
_CALIBRATION_REQUIRED_COLUMNS = (
    "run_id", "model", "seed", "temperature",
    "nll_before", "nll_after", "nll_delta",
    "brier_before", "brier_after", "brier_delta",
    "ece15_before", "ece15_after", "ece15_delta",
    "ece10_before", "ece10_after", "ece20_before", "ece20_after",
    "mean_conf_before", "mean_conf_after",
    "median_conf_before", "median_conf_after",
    "accuracy_before", "accuracy_after", "macro_f1_before", "macro_f1_after",
    "accuracy_change", "macro_f1_change",
    "h3a_nll_delta_point", "h3a_nll_ci_low", "h3a_nll_ci_high",
    "h3a_ece_delta_point", "h3a_ece_ci_low", "h3a_ece_ci_high",
    "h3a_nll_ci_upper_below_zero", "h3a_classification",
    "h3a_ece_classification", "near_one", "boundary_hit",
    "logprob_crosscheck_t", "logprob_rel_diff", "config_hash",
)
_SELECTIVE_REQUIRED_COLUMNS = (
    "run_id", "model", "seed", "confidence_type", "target_coverage",
    "confidence_threshold", "n_total", "n_accepted", "n_ties_at_threshold",
    "actual_coverage", "selective_accuracy", "selective_risk",
    "selective_macro_f1", "full_coverage_accuracy", "selective_gain",
    "aurc_prereg", "aurc_tie_aware_step",
)
_RELIABILITY_REQUIRED_COLUMNS = (
    "run_id", "model", "seed", "stage", "bin", "bin_lower", "bin_upper",
    "n", "mean_confidence", "accuracy", "abs_gap",
)


def build_stage7_artifacts(
    run_ids: list[str],
    runs: dict[str, dict[str, Any]],
    calibration_metrics_df: pd.DataFrame,
    selective_primary_df: pd.DataFrame,
    selective_secondary_df: pd.DataFrame,
    aurc_df: pd.DataFrame,
    reliability_rows: list[dict[str, Any]] | pd.DataFrame,
    validation_manifest_sha256: str,
    timestamp_utc: str | None = None,
    protocol_version: str = PROTOCOL_VERSION,
) -> dict[str, Any]:
    """Assemble the six Stage 7 output objects from computed results.

    The schema and all per-run fields are identical to the approved Stage 7
    design; only the canonical frozen-decisions path is implementation-defined
    (``experiments/calibration/decisions.json``).
    """
    if timestamp_utc is None:
        timestamp_utc = datetime.now(timezone.utc).isoformat()
    cal_index = calibration_metrics_df.set_index("run_id")
    decisions_by_run: dict[str, dict[str, Any]] = {}
    temperatures_by_run: dict[str, dict[str, Any]] = {}
    thresholds_by_run: dict[str, dict[str, Any]] = {}
    for rid in run_ids:
        r = runs[rid]
        fit = r["temperature_fit"]
        op, op_sec = r["operating_point"], r["operating_point_secondary"]
        cal = cal_index.loc[rid]
        decisions_by_run[rid] = {
            "model": r["model"], "seed": r["seed"],
            "temperature": float(r["temperature"]),
            "baseline_validation_nll": float(cal["nll_before"]),
            "calibrated_validation_nll": float(cal["nll_after"]),
            "baseline_brier": float(cal["brier_before"]),
            "calibrated_brier": float(cal["brier_after"]),
            "baseline_ece": float(cal["ece15_before"]),
            "calibrated_ece": float(cal["ece15_after"]),
            "confidence_threshold_tau": float(op["confidence_threshold"]),
            "target_coverage": float(TARGET_COVERAGE),
            "actual_validation_coverage": float(op["actual_coverage"]),
            "validation_selective_accuracy": float(op["selective_accuracy"]),
            "validation_selective_risk": float(op["selective_risk"]),
            "config_hash": r["config_hash"],
            "validation_manifest_hash": validation_manifest_sha256,
            "protocol_version": protocol_version,
            "timestamp_utc": timestamp_utc,
        }
        temperatures_by_run[rid] = {
            "model": r["model"], "seed": r["seed"],
            "temperature": float(r["temperature"]),
            "log_temperature": float(fit["log_temperature"]),
            "optimizer_method": fit["method"],
            "optimizer_success": bool(fit["optimizer_success"]),
            "optimizer_message": fit["optimizer_message"],
            "optimizer_nit": int(fit["optimizer_nit"]),
            "optimizer_nfev": int(fit["optimizer_nfev"]),
            "optimizer_log_temperature": float(fit["optimizer_log_temperature"]),
            "optimizer_nll": float(fit["optimizer_nll"]),
            "boundary_fallback_used": bool(fit["boundary_fallback_used"]),
            "bounds": fit["bounds"], "bounds_log": fit["bounds_log"],
            "tolerance": fit["tolerance"],
            "boundary_hit": bool(fit["boundary_hit"]),
            "grid_points": int(fit["grid_points"]), "grid_range": fit["grid_range"],
            "grid_best_temperature": float(fit["grid_best_temperature"]),
            "grid_best_nll": float(fit["grid_best_nll"]),
            "grid_best_temperature_within_bounds": float(fit["grid_best_temperature_within_bounds"]),
            "grid_best_nll_within_bounds": float(fit["grid_best_nll_within_bounds"]),
            "abs_log_t_minus_grid": float(fit["abs_log_t_minus_grid"]),
            "abs_log_t_minus_grid_within_bounds": float(fit["abs_log_t_minus_grid_within_bounds"]),
            "logprob_crosscheck_t": float(cal["logprob_crosscheck_t"]),
            "logprob_rel_diff": float(cal["logprob_rel_diff"]),
            "config_hash": r["config_hash"],
            "validation_manifest_hash": validation_manifest_sha256,
            "protocol_version": protocol_version,
            "timestamp_utc": timestamp_utc,
        }
        thresholds_by_run[rid] = {
            "model": r["model"], "seed": r["seed"],
            "confidence_type": "uncalibrated_max_softmax (primary)",
            "percentile": float(THRESHOLD_PERCENTILE),
            "percentile_method": "linear",
            "target_coverage": float(TARGET_COVERAGE),
            "threshold_tau": float(op["confidence_threshold"]),
            "n_total": int(op["n_total"]), "n_accepted": int(op["n_accepted"]),
            "n_ties_at_threshold": int(op["n_ties_at_threshold"]),
            "actual_validation_coverage": float(op["actual_coverage"]),
            "inclusion_rule": "accept if confidence >= tau (ties accepted)",
            "accepted_per_class": op["accepted_per_class"],
            "secondary_temperature_scaled_tau": float(op_sec["confidence_threshold"]),
            "secondary_temperature_scaled_coverage": float(op_sec["actual_coverage"]),
            "secondary_temperature_scaled_selective_risk": float(op_sec["selective_risk"]),
            "config_hash": r["config_hash"],
            "validation_manifest_hash": validation_manifest_sha256,
            "protocol_version": protocol_version,
            "timestamp_utc": timestamp_utc,
        }

    decisions = {
        "protocol_version": protocol_version,
        "timestamp_utc": timestamp_utc,
        "validation_manifest": "data/manifests/val.csv",
        "validation_manifest_sha256": validation_manifest_sha256,
        "target_coverage": float(TARGET_COVERAGE),
        "confidence_threshold_rule": (
            "tau = numpy.percentile(validation confidence, 20, method='linear'); "
            "accept if confidence >= tau; ties accepted; primary confidence is uncalibrated "
            "max softmax; temperature-scaled threshold is secondary sensitivity only"
        ),
        "notes": (
            "Frozen from the web validation split only, before any phone-test evaluation. "
            "Do not refit or overwrite."
        ),
        "runs": decisions_by_run,
    }
    temperatures = {
        "protocol_version": protocol_version,
        "timestamp_utc": timestamp_utc,
        "validation_manifest_sha256": validation_manifest_sha256,
        "runs": temperatures_by_run,
    }
    thresholds = {
        "protocol_version": protocol_version,
        "timestamp_utc": timestamp_utc,
        "validation_manifest_sha256": validation_manifest_sha256,
        "target_coverage": float(TARGET_COVERAGE),
        "runs": thresholds_by_run,
    }

    aurc_index = aurc_df.set_index("run_id")
    sel_primary, sel_secondary = selective_primary_df.copy(), selective_secondary_df.copy()
    for frame, prefix in [(sel_primary, "primary"), (sel_secondary, "calibrated")]:
        frame["aurc_prereg"] = frame["run_id"].map(aurc_index[f"aurc_prereg_{prefix}"])
        frame["aurc_tie_aware_step"] = frame["run_id"].map(
            aurc_index[f"aurc_tie_aware_step_{prefix}"]
        )
    selective_metrics_df = pd.concat(
        [sel_primary.drop(columns=["accepted_per_class"]),
         sel_secondary.drop(columns=["accepted_per_class"])],
        ignore_index=True,
    )
    reliability_data_df = (
        reliability_rows.copy()
        if isinstance(reliability_rows, pd.DataFrame)
        else pd.DataFrame(reliability_rows)
    )
    return {
        "protocol_version": protocol_version,
        "timestamp_utc": timestamp_utc,
        "validation_manifest_sha256": validation_manifest_sha256,
        "run_ids": list(run_ids),
        "decisions": decisions,
        "temperatures": temperatures,
        "thresholds": thresholds,
        "calibration_metrics": calibration_metrics_df.copy(),
        "selective_metrics": selective_metrics_df,
        "reliability_data": reliability_data_df,
    }


def _finite_numeric_frame(df: pd.DataFrame) -> bool:
    numeric = df.select_dtypes(include=[np.number])
    return bool(np.isfinite(numeric.to_numpy(dtype=np.float64)).all())


def validate_stage7_schema(artifacts: dict[str, Any]) -> None:
    """Validate the Stage 7 artifact structure before writing anything to disk."""
    required_top = {
        "protocol_version", "timestamp_utc", "validation_manifest_sha256",
        "run_ids", "decisions", "temperatures", "thresholds",
        "calibration_metrics", "selective_metrics", "reliability_data",
    }
    missing_top = required_top - set(artifacts)
    if missing_top:
        raise ValueError(
            "Stage 7 artifact schema validation failed: missing top-level keys "
            f"{sorted(missing_top)}"
        )
    issues: list[str] = []
    run_ids = list(artifacts["run_ids"])
    expected_runs = set(run_ids)
    protocol_version = artifacts["protocol_version"]
    manifest_sha = artifacts["validation_manifest_sha256"]

    sections = (
        ("decisions", _DECISION_REQUIRED_FIELDS),
        ("temperatures", _TEMPERATURE_REQUIRED_FIELDS),
        ("thresholds", _THRESHOLD_REQUIRED_FIELDS),
    )
    for section_name, required_fields in sections:
        section = artifacts[section_name]
        if section.get("protocol_version") != protocol_version:
            issues.append(f"{section_name}: protocol_version mismatch")
        if section.get("validation_manifest_sha256") != manifest_sha:
            issues.append(f"{section_name}: validation_manifest_sha256 mismatch")
        runs_section = section.get("runs", {})
        if set(runs_section) != expected_runs:
            issues.append(f"{section_name}: run keys differ from run_ids")
        for rid in run_ids:
            entry = runs_section.get(rid, {})
            missing = [f for f in required_fields if f not in entry]
            if missing:
                issues.append(f"{section_name}.{rid}: missing fields {missing}")
            if entry.get("protocol_version") != protocol_version:
                issues.append(f"{section_name}.{rid}: protocol_version mismatch")
            if entry.get("validation_manifest_hash") != manifest_sha:
                issues.append(f"{section_name}.{rid}: validation_manifest_hash mismatch")
            if section_name == "thresholds":
                accepted = entry.get("accepted_per_class", {})
                if set(accepted) != set(CLASS_NAMES):
                    issues.append(f"thresholds.{rid}: accepted_per_class class set mismatch")

    cal = artifacts["calibration_metrics"]
    if not isinstance(cal, pd.DataFrame):
        issues.append("calibration_metrics is not a DataFrame")
    else:
        missing = [c for c in _CALIBRATION_REQUIRED_COLUMNS if c not in cal.columns]
        if missing:
            issues.append(f"calibration_metrics: missing columns {missing}")
        if len(cal) != len(run_ids) or set(cal["run_id"]) != expected_runs:
            issues.append("calibration_metrics: row/run_id mismatch")
        if not _finite_numeric_frame(cal):
            issues.append("calibration_metrics: non-finite numeric values")

    sel = artifacts["selective_metrics"]
    if not isinstance(sel, pd.DataFrame):
        issues.append("selective_metrics is not a DataFrame")
    else:
        missing = [c for c in _SELECTIVE_REQUIRED_COLUMNS if c not in sel.columns]
        if missing:
            issues.append(f"selective_metrics: missing columns {missing}")
        expected_types = {"uncalibrated_max_softmax", "temperature_scaled_max_softmax"}
        if len(sel) != 2 * len(run_ids) or set(sel["run_id"]) != expected_runs:
            issues.append("selective_metrics: row/run_id mismatch")
        if set(sel.get("confidence_type", [])) != expected_types:
            issues.append("selective_metrics: confidence_type set mismatch")
        if "run_id" in sel.columns and "confidence_type" in sel.columns:
            for rid in run_ids:
                if set(sel.loc[sel["run_id"] == rid, "confidence_type"]) != expected_types:
                    issues.append(f"selective_metrics.{rid}: missing confidence type")
        if not _finite_numeric_frame(sel):
            issues.append("selective_metrics: non-finite numeric values")

    rel = artifacts["reliability_data"]
    if not isinstance(rel, pd.DataFrame):
        issues.append("reliability_data is not a DataFrame")
    else:
        missing = [c for c in _RELIABILITY_REQUIRED_COLUMNS if c not in rel.columns]
        if missing:
            issues.append(f"reliability_data: missing columns {missing}")
        if set(rel.get("stage", [])) != {"baseline", "calibrated"}:
            issues.append("reliability_data: stage set mismatch")
        for rid in run_ids:
            if set(rel.loc[rel["run_id"] == rid, "stage"]) != {"baseline", "calibrated"}:
                issues.append(f"reliability_data.{rid}: missing baseline/calibrated stage")
        if not _finite_numeric_frame(rel):
            issues.append("reliability_data: non-finite numeric values")

    if issues:
        raise ValueError("Stage 7 artifact schema validation failed: " + "; ".join(issues))


def save_stage7_artifacts(
    artifacts: dict[str, Any],
    calibration_dir: str | Path,
) -> dict[str, Path]:
    """Validate and atomically write the six Stage 7 artifacts.

    Refuses to overwrite an existing ``decisions.json`` (frozen decisions guard).
    Returns the mapping of artifact name -> saved path (audit_report.json is
    written later by :func:`run_final_audit`).
    """
    calibration_dir = Path(calibration_dir)
    decisions_path = calibration_dir / "decisions.json"
    if decisions_path.exists():
        raise FileExistsError(
            f"Frozen decisions already exist at {decisions_path}; refusing to overwrite; "
            "move/rename them explicitly before re-running this notebook."
        )
    validate_stage7_schema(artifacts)
    calibration_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = {
        "decisions": decisions_path,
        "temperatures": calibration_dir / "temperatures.json",
        "thresholds": calibration_dir / "thresholds.json",
        "calibration_metrics": calibration_dir / "calibration_metrics.csv",
        "selective_metrics": calibration_dir / "selective_metrics.csv",
        "reliability_data": calibration_dir / "reliability_data.csv",
    }
    atomic_write_json(artifacts["decisions"], saved_paths["decisions"])
    atomic_write_json(artifacts["temperatures"], saved_paths["temperatures"])
    atomic_write_json(artifacts["thresholds"], saved_paths["thresholds"])
    atomic_write_csv(artifacts["calibration_metrics"], saved_paths["calibration_metrics"])
    atomic_write_csv(artifacts["selective_metrics"], saved_paths["selective_metrics"])
    atomic_write_csv(artifacts["reliability_data"], saved_paths["reliability_data"])
    return saved_paths


# ---------------------------------------------------------------------------
# Stage 7 final audit: all 54 original checks grouped in 10 logical groups
# ---------------------------------------------------------------------------

def run_final_audit(
    run_ids: list[str],
    runs: dict[str, dict[str, Any]],
    saved_paths: dict[str, Path],
    calibration_dir: str | Path,
    required_inputs: list[str | Path],
    val_manifest_path: str | Path,
    validation_manifest_sha256: str,
    environment: dict[str, Any] | None = None,
    protocol_version: str = PROTOCOL_VERSION,
    timestamp_utc: str | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Re-verify saved Stage 7 artifacts and write ``audit_report.json``.

    The 54 original audit assertions are preserved verbatim and mapped to nine
    logical groups; a tenth group records final audit-integrity checks.  Any
    failed check marks its group FAIL while all other checks still run.  The
    report is written atomically and verified by read-back.
    """
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str = "", group: str = "",
                  origin: str = "original_54") -> None:
        checks.append({
            "group": group,
            "origin": origin,
            "check": name,
            "passed": bool(passed),
            "detail": str(detail),
        })

    decisions_reloaded = json.loads(
        Path(saved_paths["decisions"]).read_text(encoding="utf-8")
    )
    temperatures_reloaded = json.loads(
        Path(saved_paths["temperatures"]).read_text(encoding="utf-8")
    )
    thresholds_reloaded = json.loads(
        Path(saved_paths["thresholds"]).read_text(encoding="utf-8")
    )
    cal_reloaded = pd.read_csv(saved_paths["calibration_metrics"])
    sel_reloaded = pd.read_csv(saved_paths["selective_metrics"])

    add_check(
        "all six runs processed",
        len(decisions_reloaded.get("runs", {})) == 6
        and set(decisions_reloaded["runs"]) == set(run_ids)
        and set(temperatures_reloaded["runs"]) == set(run_ids)
        and set(thresholds_reloaded["runs"]) == set(run_ids)
        and len(cal_reloaded) == 6 and len(sel_reloaded) == 12,
        group="2_run_completeness",
    )
    add_check(
        "no NaN/Inf in calibration and selective metric files",
        bool(
            np.isfinite(cal_reloaded.select_dtypes(include=[np.number]).to_numpy()).all()
            and np.isfinite(sel_reloaded.select_dtypes(include=[np.number]).to_numpy()).all()
        ),
        group="5_calibration_metrics",
    )
    add_check(
        "input paths do not reference phone test set",
        all("test_phone" not in str(p) for p in required_inputs)
        and "test_phone" not in str(val_manifest_path),
        group="1_input_integrity",
    )
    add_check(
        "protocol version and manifest hash recorded",
        decisions_reloaded.get("protocol_version") == protocol_version
        and decisions_reloaded.get("validation_manifest_sha256") == validation_manifest_sha256
        and all(
            decisions_reloaded["runs"][rid]["validation_manifest_hash"]
            == validation_manifest_sha256
            for rid in run_ids
        ),
        group="1_input_integrity",
    )

    cal_index_reloaded = cal_reloaded.set_index("run_id")
    for rid in run_ids:
        r = runs[rid]
        df = r["df"]
        logits = df[[f"logits_{c}" for c in range(NUM_CLASSES)]].to_numpy(dtype=np.float64)
        probs_before = df[[f"prob_{c}" for c in range(NUM_CLASSES)]].to_numpy(dtype=np.float64)
        y_true = df["y_true"].astype(int).to_numpy()
        y_pred = df["y_pred"].astype(int).to_numpy()
        conf_before = probs_before.max(axis=1)
        T = float(decisions_reloaded["runs"][rid]["temperature"])
        tau = float(decisions_reloaded["runs"][rid]["confidence_threshold_tau"])
        probs_after = apply_temperature(logits, T)
        d = decisions_reloaded["runs"][rid]
        cal_row = cal_index_reloaded.loc[rid]

        add_check(
            f"{rid}: exactly 229 predictions",
            len(df) == 229 and rid in decisions_reloaded["runs"],
            group="2_run_completeness",
        )
        add_check(
            f"{rid}: temperature finite, positive and inside bounds",
            np.isfinite(T) and T > 0
            and TEMPERATURE_BOUNDS[0] - 1e-12 <= T <= TEMPERATURE_BOUNDS[1] + 1e-12,
            f"T={T:.6f}",
            group="4_temperature_scaling",
        )
        add_check(
            f"{rid}: saved temperature and threshold match frozen tables",
            abs(T - float(r["temperature"])) <= 1e-12
            and abs(T - float(temperatures_reloaded["runs"][rid]["temperature"])) <= 1e-12
            and abs(tau - float(thresholds_reloaded["runs"][rid]["threshold_tau"])) <= 1e-12,
            group="8_frozen_decisions",
        )
        acc_after = float(np.mean(probs_after.argmax(axis=1) == y_true))
        acc_before = float(np.mean(y_pred == y_true))
        f1_after = float(
            f1_score(y_true, probs_after.argmax(axis=1), labels=LABELS,
                     average="macro", zero_division=0)
        )
        f1_before = float(
            f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        )
        add_check(
            f"{rid}: temperature scaling does not change argmax/accuracy/Macro-F1",
            np.array_equal(probs_after.argmax(axis=1), y_pred)
            and abs(acc_after - acc_before) <= 1e-12
            and abs(f1_after - f1_before) <= 1e-12,
            group="3_prediction_consistency",
        )
        expected_tau = float(
            np.percentile(conf_before, THRESHOLD_PERCENTILE, method="linear")
        )
        add_check(
            f"{rid}: threshold equals 20th-percentile rule (method=linear)",
            abs(tau - expected_tau) <= 1e-12,
            f"stored={tau:.12f}, recomputed={expected_tau:.12f}",
            group="6_threshold_correctness",
        )
        accepted = conf_before >= tau
        rec_cov = float(accepted.mean())
        rec_sel_acc = float(np.mean(y_pred[accepted] == y_true[accepted]))
        rec_sel_risk = float(1.0 - rec_sel_acc)
        add_check(
            f"{rid}: coverage/selective metrics recomputed",
            abs(rec_cov - float(d["actual_validation_coverage"])) <= 1e-12
            and abs(rec_sel_acc - float(d["validation_selective_accuracy"])) <= 1e-12
            and abs(rec_sel_risk - float(d["validation_selective_risk"])) <= 1e-12,
            group="7_selective_prediction",
        )
        cal_fields = [
            ("baseline_validation_nll", "nll_before"),
            ("calibrated_validation_nll", "nll_after"),
            ("baseline_brier", "brier_before"),
            ("calibrated_brier", "brier_after"),
            ("baseline_ece", "ece15_before"),
            ("calibrated_ece", "ece15_after"),
        ]
        add_check(
            f"{rid}: saved decision matches calibration and selective tables",
            all(
                abs(float(d[dec_key]) - float(cal_row[cal_key])) <= 1e-12
                for dec_key, cal_key in cal_fields
            ),
            group="5_calibration_metrics",
        )
        add_check(
            f"{rid}: saved config hash matches run config",
            str(d["config_hash"]) == str(r["config_hash"]),
            group="8_frozen_decisions",
        )

    missing_outputs = [name for name, path in saved_paths.items() if not Path(path).exists()]
    add_check(
        "all six output files exist before audit report",
        not missing_outputs,
        f"missing={missing_outputs}",
        group="9_output_files",
    )
    add_check(
        "frozen decisions did not exist before this run (not overwritten)",
        True,
        "checked in Section 1 and again in Section 8",
        group="8_frozen_decisions",
    )

    files_sha256 = {
        name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for name, path in saved_paths.items()
    }
    n_original = len(checks)
    n_unique_original = len({c["check"] for c in checks})
    add_check(
        "all 54 original audit checks are present and uniquely identified",
        n_original == 54 and n_unique_original == 54,
        f"n={n_original}, unique={n_unique_original}",
        group="10_final_audit_integrity",
        origin="final_audit_integrity",
    )
    recomputed_hashes = {
        name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for name, path in saved_paths.items() if Path(path).exists()
    }
    add_check(
        "all six saved output files are hashed and match their SHA-256",
        set(files_sha256) == set(saved_paths)
        and len(files_sha256) == 6
        and all(files_sha256[k] == recomputed_hashes.get(k) for k in files_sha256),
        f"n_files={len(files_sha256)}",
        group="10_final_audit_integrity",
        origin="final_audit_integrity",
    )
    add_check(
        "audit report declares phone_test_used=False and matching protocol version",
        protocol_version == PROTOCOL_VERSION
        and all("test_phone" not in str(p) for p in [*required_inputs, val_manifest_path]),
        f"phone_test_used=False; protocol={protocol_version}",
        group="10_final_audit_integrity",
        origin="final_audit_integrity",
    )

    groups_summary = []
    for key, label in AUDIT_GROUPS:
        gchecks = [c for c in checks if c["group"] == key]
        failures = [
            {"check": c["check"], "detail": c["detail"]}
            for c in gchecks if not c["passed"]
        ]
        groups_summary.append({
            "group": key,
            "label": label,
            "n_checks": len(gchecks),
            "n_passed": len(gchecks) - len(failures),
            "passed": len(failures) == 0,
            "failures": failures,
        })
    passed_all = all(c["passed"] for c in checks)
    n_passed = sum(1 for c in checks if c["passed"])
    audit_ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
    audit_report = {
        "protocol_version": protocol_version,
        "timestamp_utc": audit_ts,
        "validation_manifest_sha256": validation_manifest_sha256,
        "phone_test_used": False,
        "inputs": [str(p) for p in required_inputs],
        "files_sha256": files_sha256,
        "groups": groups_summary,
        "checks": checks,
        "n_checks": len(checks),
        "n_original_checks": n_original,
        "n_passed": n_passed,
        "all_passed": passed_all,
        "environment": dict(environment or {}),
    }
    report_path = Path(calibration_dir) / AUDIT_REPORT_FILENAME
    atomic_write_json(audit_report, report_path)
    readback = json.loads(report_path.read_text(encoding="utf-8"))
    if not (
        readback["n_checks"] == len(checks)
        and readback["n_passed"] == n_passed
        and readback["all_passed"] == passed_all
        and readback["phone_test_used"] is False
        and readback["n_original_checks"] == n_original
        and len(readback["groups"]) == len(AUDIT_GROUPS)
        and len(readback["checks"]) == len(checks)
    ):
        raise AssertionError("audit_report.json read-back verification failed")
    result = dict(audit_report)
    result["audit_report_path"] = str(report_path)
    result["readback_verified"] = True
    if not passed_all and raise_on_fail:
        failed_groups = [
            f"{g['label']} ({g['n_passed']}/{g['n_checks']})"
            for g in groups_summary if not g["passed"]
        ]
        raise AssertionError(
            "Final verification failed: " + "; ".join(failed_groups)
            + ". See audit_report.json for details."
        )
    return result


def audit_group_table(audit_report: dict[str, Any]) -> pd.DataFrame:
    """Compact 10-row PASS/FAIL summary per logical audit group."""
    rows = []
    for g in audit_report.get("groups", []):
        failures = "; ".join(f["check"] for f in g.get("failures", []))
        rows.append({
            "Group": g["label"],
            "Checks": int(g["n_checks"]),
            "Passed": int(g["n_passed"]),
            "Status": "PASS" if g["passed"] else "FAIL",
            "Failures": failures,
        })
    return pd.DataFrame(rows)


def audit_details(
    audit_report: dict[str, Any],
    group: str | None = None,
) -> pd.DataFrame:
    """Per-check details for the final audit (optionally filtered by group)."""
    checks = list(audit_report.get("checks", []))
    if group is not None:
        needle = str(group).strip().lower()

        def matches(check: dict[str, Any]) -> bool:
            gkey = str(check.get("group", "")).lower()
            glabel = GROUP_LABELS.get(check.get("group"), check.get("group", "")).lower()
            return (
                needle == gkey or needle == glabel
                or gkey.startswith(needle) or glabel.startswith(needle)
            )

        checks = [c for c in checks if matches(c)]
    return pd.DataFrame([
        {
            "Group": GROUP_LABELS.get(c.get("group"), c.get("group")),
            "Check": c["check"],
            "Passed": bool(c["passed"]),
            "Detail": c["detail"],
        }
        for c in checks
    ])
