"""Pre-registered bootstrap procedures and decision rules (Stage 12).

Implements the statistical protocol of ``docs/hypothesis_preregistration.md``
(v1.1), Sections 4–10:

- B = 10,000 iterations, ``numpy.random.default_rng(2026)``, percentile method
  ``numpy.percentile(..., [2.5, 97.5], method="linear")``;
- fixed 10-class label set 0..9 with ``zero_division=0`` for Macro-F1;
- **H1** independent bootstrap over validation (229) and phone (200);
- **H2** paired bootstrap over phone photos, same indices for both models and all seeds;
- **H3b** paired bootstrap over phone photos before/after frozen temperature scaling;
- **H4** paired bootstrap over phone photos with frozen tau, boundary convention
  ``SA = 0`` when the accepted set is empty, and the degeneracy rule;
- secondary sensitivity: specimen-cluster bootstrap (equal-size clusters, e.g.
  50 specimens × 4 photographs on the phone test set).

All functions operate on arrays passed by the caller.  No function here reads
the phone test set from disk.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.calibration import (
    BOOTSTRAP_SEED,
    N_BOOTSTRAP,
    apply_temperature,
    bootstrap_index_matrix,
    paired_bootstrap_ece_delta,
    paired_bootstrap_nll_delta,
)

NUM_CLASSES = 10
LABELS = np.arange(NUM_CLASSES)
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5
PERCENTILE_METHOD = "linear"


# ---------------------------------------------------------------------------
# Fast fixed-label metrics (identical semantics to sklearn zero_division=0)
# ---------------------------------------------------------------------------

def _validate_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true).reshape(-1)
    yp = np.asarray(y_pred).reshape(-1)
    if len(yt) != len(yp) or len(yt) == 0:
        raise ValueError("y_true and y_pred must have the same non-zero length")
    if not np.array_equal(yt.astype(int), yt) or not np.array_equal(yp.astype(int), yp):
        raise ValueError("labels must be integers")
    yt = yt.astype(np.int64)
    yp = yp.astype(np.int64)
    if yt.min() < 0 or yt.max() >= NUM_CLASSES or yp.min() < 0 or yp.max() >= NUM_CLASSES:
        raise ValueError("labels must be in 0..9 (fixed class set)")
    return yt, yp


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """10×10 confusion matrix (rows = true, columns = predicted)."""
    yt, yp = _validate_arrays(y_true, y_pred)
    codes = yt * NUM_CLASSES + yp
    return np.bincount(codes, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)


def macro_f1_from_confusion(counts: np.ndarray) -> Any:
    """Macro-F1 over the fixed 10-class set from confusion counts (shape (..., 10, 10))."""
    counts = np.asarray(counts, dtype=np.float64)
    tp = np.diagonal(counts, axis1=-2, axis2=-1)
    fp = counts.sum(axis=-2) - tp
    fn = counts.sum(axis=-1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1.mean(axis=-1)


def per_class_f1_from_confusion(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=np.float64)
    tp = np.diagonal(counts, axis1=-2, axis2=-1)
    fp = counts.sum(axis=-2) - tp
    fn = counts.sum(axis=-1) - tp
    denom = 2.0 * tp + fp + fn
    return np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(macro_f1_from_confusion(confusion_counts(y_true, y_pred)))


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return per_class_f1_from_confusion(confusion_counts(y_true, y_pred))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt, yp = _validate_arrays(y_true, y_pred)
    return float(np.mean(yt == yp))


# ---------------------------------------------------------------------------
# Bootstrap index matrices
# ---------------------------------------------------------------------------

def independent_index_matrices(
    n_validation: int,
    n_phone: int,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Two independent resample matrices drawn sequentially from ``default_rng(seed)``.

    The validation matrix (B × n_validation) and the phone matrix (B × n_phone)
    are never linked: row b of one does not correspond to row b of the other.
    """
    rng = np.random.default_rng(int(seed))
    idx_val = rng.integers(0, int(n_validation), size=(int(n_boot), int(n_validation)), dtype=np.int64)
    idx_phone = rng.integers(0, int(n_phone), size=(int(n_boot), int(n_phone)), dtype=np.int64)
    return idx_val, idx_phone


def _cluster_members(cluster_ids: np.ndarray) -> tuple[list[Any], np.ndarray]:
    ids = np.asarray(cluster_ids).reshape(-1)
    if len(ids) == 0:
        raise ValueError("cluster_ids is empty")
    unique = list(dict.fromkeys(ids.tolist()))
    members = [np.where(ids == c)[0] for c in unique]
    sizes = {len(m) for m in members}
    if len(sizes) != 1:
        raise ValueError(
            "specimen-cluster bootstrap requires equal-size clusters "
            f"(found sizes {sorted(sizes)}); the frozen phone design is 50 specimens x 4 photos"
        )
    return unique, np.stack(members, axis=0)


def cluster_expanded_index_matrix(
    cluster_ids: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cluster bootstrap: sample clusters with replacement, include all cluster members.

    Returns an expanded ``(n_boot, n)`` index matrix usable with the same
    metric code as the photo-level bootstrap.
    """
    unique, members = _cluster_members(cluster_ids)
    n_clusters, cluster_size = members.shape
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(0, n_clusters, size=(int(n_boot), n_clusters), dtype=np.int64)
    expanded = members[sampled].reshape(int(n_boot), n_clusters * cluster_size)
    info = {"n_clusters": int(n_clusters), "cluster_size": int(cluster_size), "n_photos": int(n_clusters * cluster_size)}
    return expanded, info


def independent_cluster_index_matrices(
    n_validation: int,
    phone_cluster_ids: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Independent validation index matrix + phone specimen-cluster index matrix."""
    rng = np.random.default_rng(int(seed))
    idx_val = rng.integers(0, int(n_validation), size=(int(n_boot), int(n_validation)), dtype=np.int64)
    unique, members = _cluster_members(phone_cluster_ids)
    n_clusters, cluster_size = members.shape
    sampled = rng.integers(0, n_clusters, size=(int(n_boot), n_clusters), dtype=np.int64)
    idx_phone = members[sampled].reshape(int(n_boot), n_clusters * cluster_size)
    info = {"n_clusters": int(n_clusters), "cluster_size": int(cluster_size), "n_photos": int(n_clusters * cluster_size)}
    return idx_val, idx_phone, info


def percentile_ci(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(
        np.asarray(values, dtype=np.float64), [CI_LOW_PERCENTILE, CI_HIGH_PERCENTILE], method=PERCENTILE_METHOD
    )
    return float(low), float(high)


def _resampled_confusions(flat_codes: np.ndarray, idx_matrix: np.ndarray) -> np.ndarray:
    n_boot = int(idx_matrix.shape[0])
    out = np.empty((n_boot, NUM_CLASSES * NUM_CLASSES), dtype=np.int64)
    for b in range(n_boot):
        out[b] = np.bincount(flat_codes[idx_matrix[b]], minlength=NUM_CLASSES * NUM_CLASSES)
    return out.reshape(n_boot, NUM_CLASSES, NUM_CLASSES)


def _boot_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray) -> np.ndarray:
    yt, yp = _validate_arrays(y_true, y_pred)
    return macro_f1_from_confusion(_resampled_confusions(yt * NUM_CLASSES + yp, idx))


def _boot_per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray) -> np.ndarray:
    yt, yp = _validate_arrays(y_true, y_pred)
    return per_class_f1_from_confusion(_resampled_confusions(yt * NUM_CLASSES + yp, idx))


def _classify_delta(point: float, ci_low: float, ci_high: float) -> str:
    """Decision rule for a 'positive is better' difference (H2): supported/contrary/inconclusive."""
    if point > 0 and ci_low > 0:
        return "supported"
    if ci_high < 0:
        return "contrary evidence"
    return "inconclusive"


# ---------------------------------------------------------------------------
# H1 — independent bootstrap for the domain drop
# ---------------------------------------------------------------------------

def independent_bootstrap_domain_drop(
    val_runs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    phone_runs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    model_runs: Mapping[str, Sequence[str]],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    val_indices: np.ndarray | None = None,
    phone_indices: np.ndarray | None = None,
    cluster_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """H1: D_m = mean_s [MacroF1_val(m,s) - MacroF1_phone(m,s)] with independent bootstrap.

    ``val_runs`` / ``phone_runs`` map run_id -> (y_true, y_pred) arrays in the
    same observation order; ``model_runs`` maps model name -> ordered run ids.
    Validation and phone resamples are independent (never paired).  If
    ``cluster_labels`` is given, the phone side uses the specimen-cluster
    bootstrap sensitivity (sections 4 secondary analysis 3 and 10.5).
    """
    all_runs = [rid for rids in model_runs.values() for rid in rids]
    for rid in all_runs:
        if rid not in val_runs or rid not in phone_runs:
            raise KeyError(f"missing predictions for {rid}")
    n_val = len(val_runs[all_runs[0]][0])
    n_phone = len(phone_runs[all_runs[0]][0])
    for rid in all_runs:
        if len(val_runs[rid][0]) != n_val or len(phone_runs[rid][0]) != n_phone:
            raise ValueError("all runs must share validation and phone observation order/length")

    cluster_info = None
    if val_indices is None or phone_indices is None:
        if cluster_labels is None:
            val_indices, phone_indices = independent_index_matrices(n_val, n_phone, n_boot, seed)
        else:
            val_indices, phone_indices, cluster_info = independent_cluster_index_matrices(
                n_val, cluster_labels, n_boot, seed
            )
    if val_indices.shape != (int(n_boot), n_val) or phone_indices.shape != (int(n_boot), n_phone):
        raise ValueError("provided index matrices have unexpected shape")

    f1_val_point: dict[str, float] = {}
    f1_phone_point: dict[str, float] = {}
    f1_val_boot: dict[str, np.ndarray] = {}
    f1_phone_boot: dict[str, np.ndarray] = {}
    for rid in all_runs:
        yt_v, yp_v = val_runs[rid]
        yt_p, yp_p = phone_runs[rid]
        f1_val_point[rid] = macro_f1(yt_v, yp_v)
        f1_phone_point[rid] = macro_f1(yt_p, yp_p)
        f1_val_boot[rid] = _boot_macro_f1(yt_v, yp_v, val_indices)
        f1_phone_boot[rid] = _boot_macro_f1(yt_p, yp_p, phone_indices)

    models_out: dict[str, Any] = {}
    for model, rid_list in model_runs.items():
        per_seed = []
        drops_point = []
        drops_boot = []
        for rid in rid_list:
            d_point = f1_val_point[rid] - f1_phone_point[rid]
            d_boot = f1_val_boot[rid] - f1_phone_boot[rid]
            lo, hi = percentile_ci(d_boot)
            per_seed.append({
                "run_id": rid,
                "macro_f1_validation": f1_val_point[rid],
                "macro_f1_phone": f1_phone_point[rid],
                "domain_drop": d_point,
                "ci_low": lo,
                "ci_high": hi,
                "classification": _classify_delta(d_point, lo, hi),
                "mean_validation_macro_f1_bootstrap": float(np.mean(f1_val_boot[rid])),
                "mean_phone_macro_f1_bootstrap": float(np.mean(f1_phone_boot[rid])),
            })
            drops_point.append(d_point)
            drops_boot.append(d_boot)
        drops_point_arr = np.asarray(drops_point, dtype=np.float64)
        seed_avg_point = float(np.mean(drops_point_arr))
        seed_avg_boot = np.mean(np.stack(drops_boot, axis=0), axis=0)
        lo, hi = percentile_ci(seed_avg_boot)
        models_out[model] = {
            "estimand": "seed-averaged domain drop MacroF1_validation - MacroF1_phone",
            "domain_drop": seed_avg_point,
            "ci_low": lo,
            "ci_high": hi,
            "classification": _classify_delta(seed_avg_point, lo, hi),
            "per_seed": per_seed,
            "seed_summary": {
                "mean": float(np.mean(drops_point_arr)),
                "sd": float(np.std(drops_point_arr, ddof=1)) if len(drops_point_arr) > 1 else 0.0,
                "min": float(np.min(drops_point_arr)),
                "max": float(np.max(drops_point_arr)),
                "n_seeds_positive": int(np.sum(drops_point_arr > 0)),
            },
        }

    supported = [m for m, res in models_out.items() if res["classification"] == "supported"]
    if len(supported) == len(models_out):
        overall = "fully supported"
    elif len(supported) == 1:
        overall = "partially supported"
    else:
        overall = "not supported"

    return {
        "hypothesis": "H1",
        "method": "independent bootstrap over validation and phone (not paired)",
        "n_validation": int(n_val),
        "n_phone": int(n_phone),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resampling": "specimen_cluster" if cluster_labels is not None else "photo",
        "cluster_info": cluster_info,
        "models": models_out,
        "h1_overall": overall,
        "decision_rule": (
            "Supported for model m if D_bar_m > 0 and CI lower > 0; contrary if CI upper < 0; "
            "inconclusive if CI includes 0. H1 fully supported if both models supported, "
            "partially supported if exactly one, not supported otherwise."
        ),
    }


# ---------------------------------------------------------------------------
# H2 — paired bootstrap for the model difference
# ---------------------------------------------------------------------------

def paired_bootstrap_model_comparison(
    phone_runs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    model_runs: Mapping[str, Sequence[str]],
    *,
    model_a: str = "resnet18",
    model_b: str = "scratchcnn",
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    indices: np.ndarray | None = None,
    cluster_labels: np.ndarray | None = None,
    include_accuracy: bool = True,
    include_per_class: bool = True,
) -> dict[str, Any]:
    """H2: paired bootstrap for seed-averaged MacroF1(model_a) - MacroF1(model_b) on phone photos."""
    if model_a not in model_runs or model_b not in model_runs:
        raise KeyError("model_a and model_b must be keys of model_runs")
    runs_a = list(model_runs[model_a])
    runs_b = list(model_runs[model_b])
    if len(runs_a) != len(runs_b):
        raise ValueError("model_runs[a] and model_runs[b] must have the same number of seeds")
    all_runs = runs_a + runs_b
    for rid in all_runs:
        if rid not in phone_runs:
            raise KeyError(f"missing phone predictions for {rid}")
    n_phone = len(phone_runs[all_runs[0]][0])
    for rid in all_runs:
        if len(phone_runs[rid][0]) != n_phone:
            raise ValueError("all runs must share phone observation order/length")

    cluster_info = None
    if indices is None:
        if cluster_labels is None:
            indices = bootstrap_index_matrix(n_phone, n_boot, seed)
        else:
            indices, cluster_info = cluster_expanded_index_matrix(cluster_labels, n_boot, seed)
    if indices.shape != (int(n_boot), n_phone):
        raise ValueError("provided index matrix has unexpected shape")

    f1_point: dict[str, float] = {}
    f1_boot: dict[str, np.ndarray] = {}
    f1c_boot: dict[str, np.ndarray] = {}
    acc_point: dict[str, float] = {}
    acc_boot: dict[str, np.ndarray] = {}
    for rid in all_runs:
        yt, yp = phone_runs[rid]
        yt, yp = _validate_arrays(yt, yp)
        f1_point[rid] = macro_f1(yt, yp)
        conf = _resampled_confusions(yt * NUM_CLASSES + yp, indices)
        f1_boot[rid] = macro_f1_from_confusion(conf)
        if include_per_class:
            f1c_boot[rid] = per_class_f1_from_confusion(conf)
        if include_accuracy:
            correct = (yt == yp).astype(np.float64)
            acc_point[rid] = float(np.mean(correct))
            acc_boot[rid] = correct[indices].mean(axis=1)

    per_seed = []
    delta_point_list = []
    delta_boot_list = []
    for seed_idx, (ra, rb) in enumerate(zip(runs_a, runs_b)):
        d_point = f1_point[ra] - f1_point[rb]
        d_boot = f1_boot[ra] - f1_boot[rb]
        lo, hi = percentile_ci(d_boot)
        per_seed.append({
            "pair_index": seed_idx,
            "run_a": ra, "run_b": rb,
            "macro_f1_a": f1_point[ra], "macro_f1_b": f1_point[rb],
            "delta": d_point, "ci_low": lo, "ci_high": hi,
            "classification": _classify_delta(d_point, lo, hi),
        })
        delta_point_list.append(d_point)
        delta_boot_list.append(d_boot)

    delta_point_arr = np.asarray(delta_point_list, dtype=np.float64)
    delta_point = float(np.mean(delta_point_arr))
    delta_boot = np.mean(np.stack(delta_boot_list, axis=0), axis=0)
    ci_low, ci_high = percentile_ci(delta_boot)
    classification = _classify_delta(delta_point, ci_low, ci_high)

    result: dict[str, Any] = {
        "hypothesis": "H2",
        "method": "paired bootstrap over phone photos (same indices for both models and all seeds)",
        "model_a": model_a, "model_b": model_b,
        "estimand": f"seed-averaged phone MacroF1({model_a}) - MacroF1({model_b})",
        "n_phone": int(n_phone),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resampling": "specimen_cluster" if cluster_labels is not None else "photo",
        "cluster_info": cluster_info,
        "delta": delta_point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "classification": classification,
        "per_seed": per_seed,
        "seed_heterogeneity": {
            "n_seeds_positive": int(np.sum(delta_point_arr > 0)),
            "n_seeds_negative": int(np.sum(delta_point_arr < 0)),
            "sign_agreement_all_positive": bool(np.all(delta_point_arr > 0)),
            "sign_agreement_all_negative": bool(np.all(delta_point_arr < 0)),
            "n_per_seed_ci_low_positive": int(sum(1 for row in per_seed if row["ci_low"] > 0)),
            "mean": float(np.mean(delta_point_arr)),
            "sd": float(np.std(delta_point_arr, ddof=1)) if len(delta_point_arr) > 1 else 0.0,
            "min": float(np.min(delta_point_arr)),
            "max": float(np.max(delta_point_arr)),
            "note": "secondary, descriptive; does not change the primary decision rule",
        },
        "decision_rule": (
            "Supported if delta_bar > 0 and CI lower > 0; contrary evidence if CI upper < 0; "
            "inconclusive if CI includes 0. Primary verdict comes solely from the seed-averaged paired bootstrap."
        ),
    }
    if include_accuracy:
        acc_deltas = [acc_point[ra] - acc_point[rb] for ra, rb in zip(runs_a, runs_b)]
        acc_delta_point = float(np.mean(acc_deltas))
        acc_boot_delta = np.mean(np.stack([acc_boot[ra] - acc_boot[rb] for ra, rb in zip(runs_a, runs_b)], axis=0), axis=0)
        lo, hi = percentile_ci(acc_boot_delta)
        result["accuracy_difference_secondary"] = {
            "delta": acc_delta_point, "ci_low": lo, "ci_high": hi,
            "classification": _classify_delta(acc_delta_point, lo, hi),
            "note": "secondary, descriptive",
        }
    if include_per_class:
        per_class = []
        for c in range(NUM_CLASSES):
            c_deltas = [f1c_boot[ra][:, c] - f1c_boot[rb][:, c] for ra, rb in zip(runs_a, runs_b)]
            c_point = float(np.mean([float(per_class_f1(*phone_runs[ra])[c]) - float(per_class_f1(*phone_runs[rb])[c])
                                     for ra, rb in zip(runs_a, runs_b)]))
            c_boot = np.mean(np.stack(c_deltas, axis=0), axis=0)
            lo, hi = percentile_ci(c_boot)
            per_class.append({
                "class_id": c, "class_name": ["apple", "banana", "bell_pepper", "carrot", "cucumber",
                                              "lemon", "onion", "orange", "potato", "tomato"][c],
                "f1_difference": c_point, "ci_low": lo, "ci_high": hi,
            })
        result["per_class_f1_difference_secondary"] = {
            "note": "secondary, descriptive; seed-averaged paired bootstrap", "classes": per_class,
        }
    return result


# ---------------------------------------------------------------------------
# H3b — paired bootstrap for calibration transfer (frozen T*)
# ---------------------------------------------------------------------------

def _classify_calibration_delta(point: float, ci_low: float, ci_high: float, lower_is_better: bool) -> str:
    if lower_is_better:
        if ci_high < 0:
            return "improved"
        if ci_low > 0:
            return "worsened"
        return "no detectable change"
    if ci_low > 0:
        return "improved"
    if ci_high < 0:
        return "worsened"
    return "no detectable change"


def paired_bootstrap_calibration_transfer(
    logits: np.ndarray,
    probs_before: np.ndarray,
    y_true: np.ndarray,
    temperature: float,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    indices: np.ndarray | None = None,
    n_bins: int = 15,
) -> dict[str, Any]:
    """H3b: paired bootstrap for NLL / ECE / Brier / accuracy change after frozen T*."""
    logits = np.asarray(logits, dtype=np.float64)
    probs_before = np.asarray(probs_before, dtype=np.float64)
    y = np.asarray(y_true, dtype=int).reshape(-1)
    n = len(y)
    if probs_before.shape != (n, NUM_CLASSES) or logits.shape != (n, NUM_CLASSES):
        raise ValueError("logits / probs_before shape mismatch")
    probs_after = apply_temperature(logits, float(temperature))
    y_pred_before = probs_before.argmax(axis=1)
    if not np.array_equal(probs_after.argmax(axis=1), y_pred_before):
        raise ValueError("temperature scaling changed argmax")
    idx = bootstrap_index_matrix(n, n_boot, seed) if indices is None else np.asarray(indices)
    if idx.shape != (int(n_boot), n):
        raise ValueError("provided index matrix has unexpected shape")

    correct = (y_pred_before == y).astype(np.float64)
    conf_b = probs_before.max(axis=1)
    conf_a = probs_after.max(axis=1)

    nll_res = paired_bootstrap_nll_delta(probs_before, probs_after, y, n_boot=n_boot, seed=seed, indices=idx)
    ece_res = paired_bootstrap_ece_delta(
        conf_b, correct, conf_a, correct, n_bins=n_bins, n_boot=n_boot, seed=seed, indices=idx
    )

    onehot = np.eye(NUM_CLASSES, dtype=np.float64)[y]
    brier_per_sample_before = np.sum((probs_before - onehot) ** 2, axis=1)
    brier_per_sample_after = np.sum((probs_after - onehot) ** 2, axis=1)
    brier_delta_per_sample = brier_per_sample_after - brier_per_sample_before
    brier_point = float(np.mean(brier_delta_per_sample))
    brier_boot = brier_delta_per_sample[idx].mean(axis=1)
    brier_lo, brier_hi = percentile_ci(brier_boot)

    acc_delta = np.zeros(n, dtype=np.float64)  # invariant: argmax unchanged by temperature
    acc_point = 0.0
    acc_boot = acc_delta[idx].mean(axis=1)
    acc_lo, acc_hi = percentile_ci(acc_boot)

    def wrap(point: float, lo: float, hi: float, lower_is_better: bool, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out = {
            "delta_point": float(point), "ci_low": float(lo), "ci_high": float(hi),
            "classification": _classify_calibration_delta(point, lo, hi, lower_is_better),
        }
        if extra:
            out.update(extra)
        return out

    return {
        "hypothesis": "H3b",
        "method": "paired bootstrap over phone photos, frozen T* held fixed",
        "n": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_bins": int(n_bins),
        "temperature": float(temperature),
        "nll": wrap(nll_res["delta_point"], nll_res["ci_low"], nll_res["ci_high"], True),
        "ece": wrap(ece_res["delta_point"], ece_res["ci_low"], ece_res["ci_high"], True,
                    {"n_bins": int(n_bins)}),
        "brier": wrap(brier_point, brier_lo, brier_hi, True),
        "accuracy": wrap(acc_point, acc_lo, acc_hi, False,
                         {"unchanged_by_construction": True}),
        "decision_rule": (
            "For NLL/ECE/Brier (lower is better): improved if CI upper < 0; worsened if CI lower > 0; "
            "no detectable change if CI includes 0. Descriptive; T* is fixed before seeing test data."
        ),
    }


# ---------------------------------------------------------------------------
# H4 — paired bootstrap for selective gain (frozen tau)
# ---------------------------------------------------------------------------

def paired_bootstrap_selective_gain(
    confidences: Mapping[str, np.ndarray],
    y_true: Mapping[str, np.ndarray],
    y_pred: Mapping[str, np.ndarray],
    taus: Mapping[str, float],
    model_runs: Mapping[str, Sequence[str]],
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
    indices: np.ndarray | None = None,
    cluster_labels: np.ndarray | None = None,
    degeneracy_b0_fraction: float = 0.01,
    confidence_type: str = "uncalibrated_max_softmax (primary)",
) -> dict[str, Any]:
    """H4: seed-averaged selective gain SA(tau) - FA on phone photos with frozen tau.

    Boundary convention: if a bootstrap resample has no accepted predictions for
    a run, SA = 0.  Degeneracy rule: if B0 >= 1% of iterations for any seed of a
    model, or observed coverage is 0 for any seed, the model is reported as
    'not estimable / inconclusive at tau (degenerate coverage)'.
    """
    all_runs = [rid for rids in model_runs.values() for rid in rids]
    for rid in all_runs:
        for name, mapping in (("confidences", confidences), ("y_true", y_true), ("y_pred", y_pred), ("taus", taus)):
            if rid not in mapping:
                raise KeyError(f"missing {name} for {rid}")
    n = len(np.asarray(confidences[all_runs[0]]))
    if n == 0:
        raise ValueError("empty phone predictions")
    for rid in all_runs:
        if len(confidences[rid]) != n or len(y_true[rid]) != n or len(y_pred[rid]) != n:
            raise ValueError("all runs must share the same phone observation order/length")

    cluster_info = None
    if indices is None:
        if cluster_labels is None:
            indices = bootstrap_index_matrix(n, n_boot, seed)
        else:
            indices, cluster_info = cluster_expanded_index_matrix(cluster_labels, n_boot, seed)
    idx = np.asarray(indices)
    if idx.shape != (int(n_boot), n):
        raise ValueError("provided index matrix has unexpected shape")

    per_run: dict[str, dict[str, Any]] = {}
    for rid in all_runs:
        s = np.asarray(confidences[rid], dtype=np.float64)
        yt = np.asarray(y_true[rid], dtype=int)
        yp = np.asarray(y_pred[rid], dtype=int)
        if not np.all(np.isfinite(s)):
            raise ValueError(f"confidence contains NaN/Inf for {rid}")
        tau = float(taus[rid])
        accepted = s >= tau
        correct = (yp == yt).astype(np.float64)
        n_acc = int(accepted.sum())
        coverage = float(n_acc / n)
        full_acc = float(np.mean(correct))
        if n_acc == 0:
            sel_acc = float("nan")
            delta_point = float("nan")
        else:
            sel_acc = float(np.mean(correct[accepted]))
            delta_point = float(sel_acc - full_acc)
        acc_b = accepted[idx]                       # (B, n) bool
        corr_b = correct[idx]                       # (B, n) float
        n_acc_b = acc_b.sum(axis=1)
        sum_corr_b = (corr_b * acc_b).sum(axis=1)
        sa_b = np.divide(sum_corr_b, n_acc_b, out=np.zeros_like(sum_corr_b), where=n_acc_b > 0)
        fa_b = corr_b.mean(axis=1)
        delta_b = sa_b - fa_b
        lo, hi = percentile_ci(delta_b)
        b0 = int(np.sum(n_acc_b == 0))
        observed_zero = n_acc == 0
        boundary = (b0 / float(n_boot)) >= float(degeneracy_b0_fraction)
        if observed_zero or boundary:
            per_seed_classification = "not estimable / inconclusive at tau (degenerate coverage)"
        else:
            per_seed_classification = _classify_delta(delta_point, lo, hi)
        per_run[rid] = {
            "run_id": rid,
            "tau": tau,
            "n_accepted": n_acc,
            "coverage": coverage,
            "selective_accuracy": sel_acc,
            "full_coverage_accuracy": full_acc,
            "delta_sa": delta_point,
            "ci_low": lo,
            "ci_high": hi,
            "classification": per_seed_classification,
            "B0": b0,
            "B0_fraction": float(b0 / n_boot),
            "observed_coverage_zero": bool(observed_zero),
            "boundary_dominated_seed": bool(boundary),
            "_delta_boot": delta_b,
            "_n_acc_b_zero": (n_acc_b == 0),
        }

    models_out: dict[str, Any] = {}
    for model, rid_list in model_runs.items():
        delta_boots = [per_run[rid]["_delta_boot"] for rid in rid_list]
        seed_avg_boot = np.mean(np.stack(delta_boots, axis=0), axis=0)
        lo, hi = percentile_ci(seed_avg_boot)
        observed_deltas = [per_run[rid]["delta_sa"] for rid in rid_list]
        observed_zero = any(per_run[rid]["observed_coverage_zero"] for rid in rid_list)
        point = float("nan") if observed_zero else float(np.mean(observed_deltas))
        b0_seed_any = np.zeros(int(n_boot), dtype=bool)
        for rid in rid_list:
            b0_seed_any |= per_run[rid]["_n_acc_b_zero"]
        b0_any_iterations = int(np.sum(b0_seed_any))
        any_seed_b0_ge = any(per_run[rid]["B0_fraction"] >= float(degeneracy_b0_fraction) for rid in rid_list)
        triggered = bool(observed_zero or any_seed_b0_ge)
        if triggered:
            classification = "not estimable / inconclusive at tau (degenerate coverage)"
        else:
            classification = _classify_delta(point, lo, hi)
        per_seed_public = []
        for rid in rid_list:
            entry = {k: v for k, v in per_run[rid].items() if not k.startswith("_")}
            per_seed_public.append(entry)
        models_out[model] = {
            "estimand": "seed-averaged selective gain SA(tau) - full-coverage accuracy",
            "delta_sa": None if math.isnan(point) else point,
            "ci_low": lo,
            "ci_high": hi,
            "classification": classification,
            "coverage_per_seed": {rid: per_run[rid]["coverage"] for rid in rid_list},
            "coverage_mean": float(np.mean([per_run[rid]["coverage"] for rid in rid_list])),
            "per_seed": per_seed_public,
            "B0_any_seed_iterations": b0_any_iterations,
            "B0_any_seed_fraction": float(b0_any_iterations / n_boot),
            "degeneracy": {
                "triggered": triggered,
                "observed_coverage_zero": bool(observed_zero),
                "any_seed_B0_fraction_ge_threshold": bool(any_seed_b0_ge),
                "threshold_fraction": float(degeneracy_b0_fraction),
            },
        }

    return {
        "hypothesis": "H4",
        "method": "paired bootstrap over phone photos (same indices for all models and seeds), tau frozen",
        "confidence_type": confidence_type,
        "n_phone": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "resampling": "specimen_cluster" if cluster_labels is not None else "photo",
        "cluster_info": cluster_info,
        "boundary_convention": "SA = 0 when the resample accepted set is empty; no iteration is dropped",
        "degeneracy_rule": (
            "not estimable / inconclusive at tau if B0 >= 1% of iterations for any seed of the model "
            "or observed coverage is 0 for any seed"
        ),
        "decision_rule": (
            "Supported if seed-averaged delta_SA > 0 and CI lower > 0; contrary if CI upper < 0; "
            "inconclusive if CI includes 0; degeneracy rule overrides."
        ),
        "models": models_out,
    }


__all__ = [
    "NUM_CLASSES", "LABELS", "CI_LOW_PERCENTILE", "CI_HIGH_PERCENTILE",
    "confusion_counts", "macro_f1_from_confusion", "per_class_f1_from_confusion",
    "macro_f1", "per_class_f1", "accuracy", "independent_index_matrices",
    "cluster_expanded_index_matrix", "independent_cluster_index_matrices",
    "percentile_ci", "independent_bootstrap_domain_drop", "paired_bootstrap_model_comparison",
    "paired_bootstrap_calibration_transfer", "paired_bootstrap_selective_gain",
]
