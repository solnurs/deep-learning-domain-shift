"""Synthetic checks for Stage 7 calibration and selective prediction helpers.

Run from the repository root:  python3 tests/test_calibration.py

All arrays and DataFrames are generated in memory.  No real validation
predictions, checkpoints, Drive files or phone-test data are accessed.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import calibration as cal

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    print(("PASS " if condition else "FAIL ") + name + (f" | {detail}" if detail else ""))


def approx(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) <= tol


def ref_ece(conf: np.ndarray, corr: np.ndarray, n_bins: int) -> float:
    """Independent ECE reference using np.digitize (same documented bin rule)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges, right=False) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += (mask.sum() / len(conf)) * abs(corr[mask].mean() - conf[mask].mean())
    return float(total)


def test_softmax_and_probability_metrics() -> None:
    print("\n== 1. Softmax, NLL, Brier and classification metrics ==")
    rng = np.random.default_rng(12345)
    logits = rng.normal(0, 3, size=(50, 10))
    p = cal.softmax(logits)
    check("softmax rows sum to 1", np.allclose(p.sum(axis=1), 1.0, atol=1e-12))
    check("softmax non-negative", bool((p >= 0).all()))
    check("softmax shift invariant", np.allclose(cal.softmax(logits + 100.0), p, atol=1e-12))
    expected_row = math.exp(2.0) / (math.exp(2.0) + 9)
    expected_rest = 1.0 / (math.exp(2.0) + 9)
    check(
        "softmax ten-class hand value",
        np.allclose(
            cal.softmax(np.array([[2.0] + [0.0] * 9])),
            np.array([[expected_row] + [expected_rest] * 9]),
        ),
    )
    probs_simplex = rng.dirichlet(np.ones(10), size=30)
    check(
        "reconstruct_log_probs roundtrip",
        np.allclose(cal.softmax(cal.reconstruct_log_probs(probs_simplex)), probs_simplex, atol=1e-12),
    )
    p_zero = np.array([[1.0] + [0.0] * 9])
    check(
        "reconstruct_log_probs handles zero probabilities",
        np.allclose(cal.softmax(cal.reconstruct_log_probs(p_zero)), p_zero, atol=1e-12),
    )

    y2 = np.array([0, 1])
    probs2 = np.zeros((2, 10))
    probs2[0, 0], probs2[0, 1], probs2[0, 2] = 0.7, 0.2, 0.1
    probs2[1, 0], probs2[1, 1], probs2[1, 2] = 0.1, 0.8, 0.1
    expected_nll = -0.5 * (math.log(0.7) + math.log(0.8))
    expected_brier = 0.5 * (
        ((0.7 - 1) ** 2 + 0.2 ** 2 + 0.1 ** 2)
        + (0.1 ** 2 + (0.8 - 1) ** 2 + 0.1 ** 2)
    )
    check("NLL hand value", approx(cal.multiclass_nll(probs2, y2), expected_nll))
    check("Brier hand value", approx(cal.multiclass_brier(probs2, y2), expected_brier))
    zero_row = np.array([[0.0] + [0.0] * 9])
    check("NLL clips zero probability to a finite large value",
          np.isfinite(cal.multiclass_nll(zero_row, np.array([0])))
          and cal.multiclass_nll(zero_row, np.array([0])) > 600)

    y_true = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 1, 2, 2, 2, 0, 2])
    pc = np.full((10, 10), 0.005)
    for i, yp in enumerate(y_pred):
        pc[i, yp] = 0.955
    pc = pc / pc.sum(axis=1, keepdims=True)
    cm = cal.classification_metrics(y_true, y_pred, pc)
    f1s = []
    for c in range(10):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else 2 * tp / denom)
    check("classification accuracy hand value", approx(cm["accuracy"], 8 / 10))
    check("classification macro F1 hand value", approx(cm["macro_f1"], float(np.mean(f1s))))
    check("classification ECE15 consistency",
          approx(cm["ece15"], cal.ece_bins(pc.max(axis=1), (y_pred == y_true).astype(float), 15)[0]))
    check("classification NLL/Brier consistency",
          approx(cm["nll"], cal.multiclass_nll(pc, y_true))
          and approx(cm["brier"], cal.multiclass_brier(pc, y_true)))
    check("classification metric keys present",
          {"n", "accuracy", "macro_precision", "macro_recall", "macro_f1",
           "weighted_f1", "nll", "brier", "ece15", "ece10", "ece20",
           "mean_confidence", "median_confidence"} <= set(cm))


def test_ece_bins_and_sensitivity() -> None:
    print("\n== 2. ECE and bin boundary semantics ==")
    conf3 = np.array([0.95, 0.80, 0.30])
    corr3 = np.array([1.0, 0.0, 0.0])
    ece3, rows3 = cal.ece_bins(conf3, corr3, 15)
    expected_ece3 = (abs(1.0 - 0.95) + abs(0.0 - 0.80) + abs(0.0 - 0.30)) / 3
    check("ECE15 hand value", approx(ece3, expected_ece3))
    check("ECE bins hand indices", [r["bin"] for r in rows3] == [4, 12, 14])
    check("ECE empty bins skipped", sum(r["n"] for r in rows3) == 3 and len(rows3) == 3)
    gaps3 = {r["bin"]: r["abs_gap"] for r in rows3}
    check("ECE per-bin gaps hand values",
          approx(gaps3[4], 0.3) and approx(gaps3[12], 0.8) and approx(gaps3[14], 0.05))

    # n_bins=4 gives binary-exact edges [0, 0.25, 0.5, 0.75, 1.0].
    conf_edge = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    _, edge_rows = cal.ece_bins(conf_edge, np.ones(5), 4)
    check("ECE interior boundary goes to upper bin; 1.0 to last bin",
          [r["bin"] for r in edge_rows] == [0, 1, 2, 3])
    check("ECE last bin contains 0.75 and 1.0", edge_rows[-1]["n"] == 2)

    rng = np.random.default_rng(777)
    for n_bins in (10, 15, 20):
        conf = rng.random(80)
        corr = rng.integers(0, 2, size=80).astype(float)
        ece_val, _ = cal.ece_bins(conf, corr, n_bins)
        check(f"ECE matches independent reference B={n_bins}",
              approx(ece_val, ref_ece(conf, corr, n_bins)))
        check(f"ece_score equals ece_bins B={n_bins}",
              approx(cal.ece_score(conf, corr, n_bins), ece_val))
        idx = rng.integers(0, 80, size=80)
        bidx, cvals, rvals = cal._ece_precompute(conf, corr, n_bins)
        efficient = cal._ece_from_resample(idx, bidx, cvals, rvals, n_bins)
        direct = ref_ece(conf[idx], corr[idx], n_bins)
        check(f"bootstrap ECE fast path equals direct ECE B={n_bins}",
              approx(efficient, direct))
    conf_s = np.array([0.95, 0.95, 0.55, 0.55, 0.45, 0.45])
    corr_s = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    check("ECE sensitivity uses 10 and 20 bins",
          approx(cal.ece_score(conf_s, corr_s, 10), ref_ece(conf_s, corr_s, 10))
          and approx(cal.ece_score(conf_s, corr_s, 20), ref_ece(conf_s, corr_s, 20)))


def test_temperature_scaling() -> None:
    print("\n== 3. Temperature scaling ==")
    rng = np.random.default_rng(2027)
    n = 600
    logits = rng.normal(0, 2.0, size=(n, 10))
    true_t = 2.5
    probs_true = cal.softmax(logits / true_t)
    y = np.array([rng.choice(10, p=row) for row in probs_true])
    t0 = time.time()
    fit = cal.fit_temperature(logits, y)
    print(f"  fit_temperature N={n}: {time.time() - t0:.2f}s, T={fit['temperature']:.6f}")
    check("temperature recovery near generative T (synthetic)",
          abs(fit["temperature"] - true_t) / true_t < 0.30)
    check("fitted T inside bounds",
          cal.TEMPERATURE_BOUNDS[0] <= fit["temperature"] <= cal.TEMPERATURE_BOUNDS[1])
    check("fitted T reduces NLL", fit["nll_after"] < fit["nll_before"])
    check("nll_improvement field consistency",
          approx(fit["nll_improvement"], fit["nll_before"] - fit["nll_after"]))
    check("optimizer reports success", fit["optimizer_success"] is True)
    check("interior optimum not flagged boundary", fit["boundary_hit"] is False)
    check("optimizer agrees with dense grid", fit["abs_log_t_minus_grid"] <= 0.01)
    check("dense-grid configuration recorded",
          fit["grid_points"] == cal.TEMPERATURE_GRID_POINTS
          and fit["grid_range"] == list(cal.TEMPERATURE_GRID_RANGE))
    check("optimizer bounds and tolerance recorded",
          fit["bounds"] == list(cal.TEMPERATURE_BOUNDS) and fit["tolerance"] == cal.TEMPERATURE_TOL)
    check("T and log T consistent",
          approx(fit["temperature"], math.exp(fit["log_temperature"]), 1e-12))
    grid_log_t = np.linspace(math.log(0.01), math.log(100.0), 10000)
    sample_nll = min(cal.nll_from_log_temperature(lt, logits, y) for lt in grid_log_t[::17])
    check("fitted NLL beats sampled dense-grid values", fit["nll_after"] <= sample_nll + 1e-9)
    check("reported grid best is best of dense grid", fit["grid_best_nll"] <= sample_nll + 1e-12)

    for t_test in (0.05, 0.3, 1.0, 2.5, 17.0, 50.0):
        probs_t = cal.apply_temperature(logits, t_test)
        check(f"argmax invariant T={t_test}",
              np.array_equal(probs_t.argmax(axis=1), logits.argmax(axis=1)))
        check(f"apply_temperature sums to 1 T={t_test}",
              np.allclose(probs_t.sum(axis=1), 1.0, atol=1e-12))

    probs = cal.softmax(logits)
    fit_logp = cal.fit_temperature(cal.reconstruct_log_probs(probs), y)
    rel_diff = abs(fit_logp["temperature"] - fit["temperature"]) / fit["temperature"]
    check("log-probability reconstruction cross-check T matches", rel_diff < 1e-5,
          f"rel_diff={rel_diff:.3e}")
    try:
        cal.apply_temperature(logits, 0.0)
        check("apply_temperature rejects T=0", False)
    except ValueError:
        check("apply_temperature rejects T=0", True)

    logits_lo = np.tile(np.array([3.0] + [0.0] * 9), (30, 1))
    fit_lo = cal.fit_temperature(logits_lo, np.zeros(30, dtype=int))
    check("lower boundary flagged near T=0.05",
          fit_lo["boundary_hit"] is True
          and 0.05 - 1e-9 <= fit_lo["temperature"] <= 0.05 * 1.01 + 1e-9)
    check("lower boundary fit reduces NLL", fit_lo["nll_after"] < fit_lo["nll_before"])
    fit_hi = cal.fit_temperature(logits_lo, np.ones(30, dtype=int))
    check("upper boundary flagged near T=50",
          fit_hi["boundary_hit"] is True
          and abs(fit_hi["temperature"] - 50.0) < 1e-6)
    check("upper boundary fit reduces NLL", fit_hi["nll_after"] < fit_hi["nll_before"])

    rng_cal = np.random.default_rng(909)
    logits_cal = rng_cal.normal(0, 2.0, size=(2000, 10))
    probs_cal_true = cal.softmax(logits_cal)
    y_cal = np.array([rng_cal.choice(10, p=row) for row in probs_cal_true])
    fit_cal = cal.fit_temperature(logits_cal, y_cal)
    check("calibrated synthetic data gives T near 1",
          abs(fit_cal["temperature"] - 1.0) < 0.12, f"T={fit_cal['temperature']:.4f}")


def test_bootstrap_helpers() -> None:
    print("\n== 4. Paired bootstrap and H3a ==")
    idx = cal.bootstrap_index_matrix(23, 123, cal.BOOTSTRAP_SEED)
    check("bootstrap index matrix shape", idx.shape == (123, 23))
    check("bootstrap indices in range", idx.min() >= 0 and idx.max() < 23)
    check("bootstrap deterministic for same seed",
          np.array_equal(idx, cal.bootstrap_index_matrix(23, 123, cal.BOOTSTRAP_SEED)))
    check("bootstrap differs for different seed",
          not np.array_equal(idx, cal.bootstrap_index_matrix(23, 123, cal.BOOTSTRAP_SEED + 1)))

    rng = np.random.default_rng(55)
    n = 40
    logits = rng.normal(0, 1.5, size=(n, 10))
    probs_before = cal.softmax(logits)
    y = rng.integers(0, 10, size=n)
    temperature = 1.8
    probs_after = cal.apply_temperature(logits, temperature)
    n_boot = 80
    idx_b = cal.bootstrap_index_matrix(n, n_boot, cal.BOOTSTRAP_SEED)
    res_nll = cal.paired_bootstrap_nll_delta(
        probs_before, probs_after, y, n_boot=n_boot, seed=cal.BOOTSTRAP_SEED, indices=idx_b
    )
    delta_each = (
        -np.log(np.clip(probs_after[np.arange(n), y], 1e-300, None))
        + np.log(np.clip(probs_before[np.arange(n), y], 1e-300, None))
    )
    boot_nll = delta_each[idx_b].mean(axis=1)
    lo_ref, hi_ref = np.percentile(boot_nll, [2.5, 97.5], method="linear")
    check("paired NLL delta point", approx(res_nll["delta_point"], delta_each.mean()))
    check("paired NLL bootstrap CI matches manual",
          approx(res_nll["ci_low"], lo_ref) and approx(res_nll["ci_high"], hi_ref))
    check("paired NLL point inside its CI (synthetic)",
          res_nll["ci_low"] <= res_nll["delta_point"] <= res_nll["ci_high"])
    check("paired NLL n_boot recorded", res_nll["n_boot"] == n_boot)
    check("paired NLL bootstrap deterministic",
          cal.paired_bootstrap_nll_delta(
              probs_before, probs_after, y, n_boot=n_boot, seed=cal.BOOTSTRAP_SEED
          ) == res_nll)
    check("paired NLL respects custom n_boot",
          cal.paired_bootstrap_nll_delta(probs_before, probs_after, y, n_boot=5, seed=99)["n_boot"] == 5)

    conf_before = probs_before.max(axis=1)
    correct = (probs_before.argmax(axis=1) == y).astype(float)
    conf_after = probs_after.max(axis=1)
    boot_ece = np.empty(n_boot)
    for b in range(n_boot):
        res = idx_b[b]
        boot_ece[b] = (
            cal.ece_score(conf_after[res], correct[res], 15)
            - cal.ece_score(conf_before[res], correct[res], 15)
        )
    ece_point = cal.ece_score(conf_after, correct, 15) - cal.ece_score(conf_before, correct, 15)
    res_ece = cal.paired_bootstrap_ece_delta(
        conf_before, correct, conf_after, correct, 15, n_boot, cal.BOOTSTRAP_SEED, idx_b
    )
    lo_e, hi_e = np.percentile(boot_ece, [2.5, 97.5], method="linear")
    check("paired ECE delta point", approx(res_ece["delta_point"], ece_point))
    check("paired ECE bootstrap CI matches manual",
          approx(res_ece["ci_low"], lo_e) and approx(res_ece["ci_high"], hi_e))

    h3a = cal.conditional_h3a_bootstrap(
        logits, probs_before, probs_before.argmax(axis=1), y, temperature,
        n_bins=15, n_boot=100, seed=cal.BOOTSTRAP_SEED,
    )
    check("H3a bootstrap keys",
          {"nll", "ece", "interpretation", "n_boot", "seed", "n_bins", "n"} <= set(h3a))
    check("H3a bootstrap metadata",
          h3a["n_boot"] == 100 and h3a["seed"] == cal.BOOTSTRAP_SEED
          and h3a["n_bins"] == 15 and h3a["n"] == n)
    check("H3a interpretation labelled conditional",
          "conditional" in h3a["interpretation"].lower())
    check("H3a NLL point equals after-before",
          approx(h3a["nll"]["delta_point"],
                 cal.multiclass_nll(probs_after, y) - cal.multiclass_nll(probs_before, y)))
    check("H3a ECE point equals after-before",
          approx(h3a["ece"]["delta_point"],
                 cal.ece_score(conf_after, correct, 15) - cal.ece_score(conf_before, correct, 15)))
    check("H3a NLL CI finite",
          np.isfinite([h3a["nll"]["ci_low"], h3a["nll"]["ci_high"]]).all())
    idx_h = cal.bootstrap_index_matrix(n, 100, cal.BOOTSTRAP_SEED)
    boot_nll_h = delta_each[idx_h].mean(axis=1)
    lo_h, hi_h = np.percentile(boot_nll_h, [2.5, 97.5], method="linear")
    check("H3a uses same bootstrap indices for before/after",
          approx(h3a["nll"]["ci_low"], lo_h) and approx(h3a["nll"]["ci_high"], hi_h))
    h3a_rep = cal.conditional_h3a_bootstrap(
        logits, probs_before, probs_before.argmax(axis=1), y, temperature,
        n_bins=15, n_boot=100, seed=cal.BOOTSTRAP_SEED,
    )
    check("H3a bootstrap deterministic", h3a == h3a_rep)
    try:
        bad_pred = probs_before.argmax(axis=1).copy()
        bad_pred[0] = (bad_pred[0] + 1) % 10
        cal.conditional_h3a_bootstrap(logits, probs_before, bad_pred, y, temperature, n_boot=5)
        check("H3a raises when y_pred != argmax", False)
    except ValueError:
        check("H3a raises when y_pred != argmax", True)


def test_selective_prediction() -> None:
    print("\n== 5. Selective prediction and ties ==")
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.2])
    y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    y_true = np.array([0, 1, 2, 0, 4, 0, 6, 7, 9, 0])
    op = cal.selective_operating_point(conf, y_pred, y_true, 0.80)
    accepted = conf >= 0.2
    sel_acc = float(np.mean(y_pred[accepted] == y_true[accepted]))
    full_acc = float(np.mean(y_pred == y_true))
    check("selective tau equals 20th percentile hand value",
          approx(op["confidence_threshold"], 0.2))
    check("selective accepted count with ties", op["n_total"] == 10 and op["n_accepted"] == 9)
    check("selective coverage with ties", approx(op["actual_coverage"], 0.9))
    check("selective ties at tau counted", op["n_ties_at_threshold"] == 2)
    check("selective accuracy hand value", approx(op["selective_accuracy"], sel_acc))
    check("selective risk hand value", approx(op["selective_risk"], 1 - sel_acc))
    check("full-coverage accuracy hand value",
          approx(full_acc, 0.6) and approx(op["full_coverage_accuracy"], full_acc))
    check("selective gain hand value", approx(op["selective_gain"], sel_acc - full_acc))
    check("accepted_per_class sums to accepted count",
          sum(op["accepted_per_class"].values()) == op["n_accepted"])
    check("accepted_per_class has fixed class names",
          set(op["accepted_per_class"]) == set(cal.CLASS_NAMES))
    expected_apc = {
        cal.CLASS_NAMES[c]: int(np.sum(accepted & (y_true == c))) for c in range(10)
    }
    check("accepted_per_class matches independent count", op["accepted_per_class"] == expected_apc)
    check("accepted_per_class counts apple correctly", op["accepted_per_class"]["apple"] == 4)
    perm = np.array([9, 0, 5, 1, 8, 2, 7, 3, 6, 4])
    op_perm = cal.selective_operating_point(conf[perm], y_pred[perm], y_true[perm], 0.80)
    check("selective operating point permutation invariant",
          approx(op_perm["confidence_threshold"], op["confidence_threshold"])
          and op_perm["n_accepted"] == op["n_accepted"]
          and approx(op_perm["selective_accuracy"], op["selective_accuracy"]))
    op_eq = cal.selective_operating_point(np.full(10, 0.5), y_pred, y_true, 0.80)
    check("all-tied confidences accepted together",
          approx(op_eq["confidence_threshold"], 0.5)
          and op_eq["n_accepted"] == 10 and approx(op_eq["selective_gain"], 0.0))

    rng = np.random.default_rng(31)
    for _ in range(20):
        n = int(rng.integers(5, 60))
        s = rng.random(n)
        yp = rng.integers(0, 10, size=n)
        yt = rng.integers(0, 10, size=n)
        op_r = cal.selective_operating_point(s, yp, yt, 0.80)
        tau_ref = float(np.percentile(s, 20, method="linear"))
        mask = s >= tau_ref
        check("selective tau matches np.percentile",
              approx(op_r["confidence_threshold"], tau_ref, 1e-15))
        check("selective coverage matches mask",
              abs(op_r["actual_coverage"] - mask.mean()) < 1e-12)
        check("selective accuracy matches mask",
              abs(op_r["selective_accuracy"] - np.mean(yp[mask] == yt[mask])) < 1e-12)


def test_risk_coverage_and_aurc() -> None:
    print("\n== 6. Risk-coverage curves and AURC ==")
    conf = np.array([0.95, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.05])
    y_pred = np.arange(10)
    y_true = np.array([0, 1, 2, 3, 9, 5, 6, 7, 8, 0])
    err = (y_pred != y_true).astype(float)
    risks_ref = np.cumsum(err) / np.arange(1, 11)
    aurc_ref = float(np.mean(risks_ref))
    aurc_expected = (1 / 5 + 1 / 6 + 1 / 7 + 1 / 8 + 1 / 9 + 2 / 10) / 10
    check("AURC hand arithmetic", approx(aurc_ref, aurc_expected))
    check("AURC prereg hand value (no ties)", approx(cal.aurc_prereg(conf, y_pred, y_true), aurc_ref))
    check("tie-aware AURC equals prereg with no ties",
          approx(cal.aurc_tie_aware_step(conf, y_pred, y_true), aurc_ref))

    conf_t = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    yp_t = np.array([0, 1, 2, 3, 4])
    yt_t = np.array([0, 1, 0, 3, 4])
    aurc_t_ref = (0 + 0 + 1 / 3 + 1 / 4 + 1 / 5) / 5
    check("AURC prereg tie-break by original manifest order",
          approx(cal.aurc_prereg(conf_t, yp_t, yt_t), aurc_t_ref))
    aurc_step_ref = 0.2 * 0.0 + (0.8 - 0.2) * 0.25 + (1.0 - 0.8) * 0.2
    check("tie-aware step AURC hand value",
          approx(cal.aurc_tie_aware_step(conf_t, yp_t, yt_t), aurc_step_ref))
    perm_t = np.array([2, 0, 1, 3, 4])
    check("tie-aware AURC permutation invariant",
          approx(cal.aurc_tie_aware_step(conf_t[perm_t], yp_t[perm_t], yt_t[perm_t]), aurc_step_ref))
    aurc_perm_expected = (0 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5) / 5
    check("AURC prereg order-dependence under ties",
          approx(cal.aurc_prereg(conf_t[perm_t], yp_t[perm_t], yt_t[perm_t]), aurc_perm_expected)
          and abs(cal.aurc_prereg(conf_t[perm_t], yp_t[perm_t], yt_t[perm_t]) - aurc_t_ref) > 1e-6)

    curve = cal.risk_coverage_curve(conf_t, yp_t, yt_t)
    check("risk-coverage one row per unique threshold", len(curve) == 3)
    check("risk-coverage coverage increasing",
          bool((np.diff(curve["coverage"].to_numpy()) > 0).all()))
    check("risk-coverage ends at coverage 1", approx(curve["coverage"].iloc[-1], 1.0))
    check("risk-coverage final accuracy equals full accuracy",
          approx(curve["selective_accuracy"].iloc[-1], np.mean(yp_t == yt_t)))
    check("risk-coverage middle risk hand value", approx(curve["selective_risk"].iloc[1], 0.25))

    rng = np.random.default_rng(88)
    for _ in range(10):
        n = int(rng.integers(5, 50))
        conf_r = rng.permutation(n) / n
        yp_r = rng.integers(0, 10, size=n)
        yt_r = rng.integers(0, 10, size=n)
        order = np.argsort(-conf_r, kind="stable")
        err_r = (yp_r[order] != yt_r[order]).astype(float)
        ref_a = float(np.mean(np.cumsum(err_r) / np.arange(1, n + 1)))
        check("AURC random reference no ties",
              approx(cal.aurc_prereg(conf_r, yp_r, yt_r), ref_a))
        check("tie-aware AURC random reference no ties",
              approx(cal.aurc_tie_aware_step(conf_r, yp_r, yt_r), ref_a))


def test_prediction_validation() -> None:
    print("\n== 7. Prediction frame validation ==")
    rng = np.random.default_rng(404)
    n = 8
    val_df = pd.DataFrame({
        "candidate_id": [f"cand_{i}" for i in range(n)],
        "class_id": np.array([0, 1, 2, 3, 4, 5, 6, 7]),
        "class_name": [cal.CLASS_NAMES[i] for i in range(8)],
    })
    logits = rng.normal(0, 1.5, size=(n, 10))
    probs = cal.softmax(logits)
    y_pred = probs.argmax(axis=1)
    base = pd.DataFrame({
        "candidate_id": val_df["candidate_id"].copy(),
        "y_true": val_df["class_id"].copy(),
        "y_pred": y_pred.copy(),
        "confidence": probs.max(axis=1).copy(),
        **{f"logits_{c}": logits[:, c] for c in range(10)},
        **{f"prob_{c}": probs[:, c] for c in range(10)},
        "seed": 0,
        "model": "scratchcnn",
        "checkpoint_epoch": 5,
    })
    base = base[list(cal.EXPECTED_PREDICTION_COLUMNS)]
    res = cal.validate_prediction_frame(base, val_df, "scratchcnn", 0, expected_rows=n)
    check("valid synthetic prediction frame passes",
          res["passed"] and res["issues"] == [], str(res["issues"]))
    check("valid frame counts",
          res["rows"] == n and res["unique_candidate_ids"] == n and res["n_missing_values"] == 0)
    check("valid frame manifest match", res["manifest_match"] is True)
    check("valid frame numeric errors tiny",
          res["max_prob_sum_error"] < 1e-12
          and res["max_confidence_error"] < 1e-12
          and res["max_softmax_prob_diff"] < 1e-12)

    def expect_fail(name: str, df: pd.DataFrame, needle: str) -> None:
        r = cal.validate_prediction_frame(df, val_df, "scratchcnn", 0, expected_rows=n)
        ok = (not r["passed"]) and any(needle in issue for issue in r["issues"])
        check(f"invalid frame rejected: {name}", ok, str(r["issues"]))

    cols_swapped = list(base.columns)
    cols_swapped[4], cols_swapped[5] = cols_swapped[5], cols_swapped[4]
    expect_fail("column order", base[cols_swapped], "column")
    expect_fail("row count", base.iloc[:-1].reset_index(drop=True), "row count")
    dup = base.copy()
    dup.loc[1, "candidate_id"] = dup.loc[0, "candidate_id"]
    expect_fail("duplicate candidate_id", dup, "unique")
    nan_df = base.copy()
    nan_df.loc[0, "y_true"] = np.nan
    expect_fail("NaN value", nan_df, "missing")
    ps = base.copy()
    ps["prob_0"] = ps["prob_0"] + 1e-4
    ps["confidence"] = ps[[f"prob_{c}" for c in range(10)]].max(axis=1)
    expect_fail("probability row sums", ps, "row sums")
    ce = base.copy()
    ce.loc[0, "confidence"] = ce.loc[0, "confidence"] + 1e-6
    expect_fail("confidence mismatch", ce, "confidence")
    yp = base.copy()
    yp.loc[0, "y_pred"] = (int(yp.loc[0, "y_pred"]) + 1) % 10
    expect_fail("y_pred != argmax", yp, "argmax")
    sx = base.copy()
    sx["logits_0"] = sx["logits_0"] + 5.0
    expect_fail("softmax mismatch", sx, "softmax")
    out = base.copy()
    out.loc[0, "y_true"] = 10
    expect_fail("label outside 0..9", out, "labels")
    seed_bad = base.copy()
    seed_bad["seed"] = 1
    expect_fail("seed mismatch", seed_bad, "seed")
    model_bad = base.copy()
    model_bad["model"] = "resnet18"
    expect_fail("model mismatch", model_bad, "model")
    idswap = base.copy()
    idswap.loc[[0, 1], "candidate_id"] = idswap.loc[[1, 0], "candidate_id"].to_numpy()
    expect_fail("candidate_id order differs", idswap, "order/set")
    yt_bad = base.copy()
    yt_bad.loc[0, "y_true"] = (int(yt_bad.loc[0, "y_true"]) + 1) % 10
    expect_fail("y_true differs from manifest", yt_bad, "manifest")
    missing_col = base.drop(columns=["prob_9"])
    expect_fail("missing required column", missing_col, "missing")

    b32 = base.copy()
    logits32 = logits.astype(np.float32)
    probs32 = cal.softmax(logits32.astype(np.float64)).astype(np.float32)
    for c in range(10):
        b32[f"logits_{c}"] = logits32[:, c].astype(np.float64)
        b32[f"prob_{c}"] = probs32[:, c].astype(np.float64)
    b32["y_pred"] = probs32.argmax(axis=1).astype(int)
    b32["confidence"] = probs32.max(axis=1).astype(np.float64)
    res32 = cal.validate_prediction_frame(b32, val_df, "scratchcnn", 0, expected_rows=n)
    check("float32-rounded frame passes", res32["passed"], str(res32["issues"]))


def test_atomic_writes() -> None:
    print("\n== 8. Atomic JSON and CSV writes ==")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        json_path = root / "nested" / "decisions.json"
        cal.atomic_write_json({"run": "synthetic", "values": [1.0, 2.0]}, json_path)
        check("atomic JSON creates parent directories and file",
              json_path.exists() and json.loads(json_path.read_text(encoding="utf-8"))["run"] == "synthetic")
        check("atomic JSON leaves no temporary file",
              not json_path.with_name(json_path.name + ".tmp").exists())
        json_path.write_text('{"old": true}', encoding="utf-8")
        try:
            cal.atomic_write_json({"bad": float("nan")}, json_path)
            check("atomic JSON rejects NaN", False)
        except ValueError:
            check("atomic JSON rejects NaN", True)
        check("failed atomic JSON write preserves existing file",
              json.loads(json_path.read_text(encoding="utf-8")) == {"old": True})
        check("failed atomic JSON write leaves no temporary file",
              not json_path.with_name(json_path.name + ".tmp").exists())

        csv_path = root / "nested" / "metrics.csv"
        frame = pd.DataFrame({"run_id": ["r0", "r1"], "value": [1.5, 2.5]})
        cal.atomic_write_csv(frame, csv_path)
        loaded = pd.read_csv(csv_path)
        check("atomic CSV writes identical content", loaded.equals(frame))
        check("atomic CSV leaves no temporary file",
              not csv_path.with_name(csv_path.name + ".tmp").exists())
        cal.atomic_write_csv(pd.DataFrame({"run_id": ["r2"], "value": [3.5]}), csv_path)
        check("atomic CSV replaces existing file",
              pd.read_csv(csv_path)["run_id"].tolist() == ["r2"])


def test_full_size_synthetic_workflow() -> None:
    print("\n== 9. Full-size synthetic workflow benchmark ==")
    rng = np.random.default_rng(2026)
    n = 229
    logits = rng.normal(0, 2.5, size=(n, 10))
    probs_true = cal.softmax(logits / 1.7)
    y = np.array([rng.choice(10, p=row) for row in probs_true])
    probs_before = cal.softmax(logits)
    t0 = time.time()
    fit = cal.fit_temperature(logits, y)
    t_fit = time.time() - t0
    t0 = time.time()
    h3a = cal.conditional_h3a_bootstrap(
        logits, probs_before, probs_before.argmax(axis=1), y,
        fit["temperature"], n_bins=15, n_boot=cal.N_BOOTSTRAP, seed=cal.BOOTSTRAP_SEED,
    )
    t_boot = time.time() - t0
    print(f"  N=229 synthetic: fit {t_fit:.2f}s, H3a 10,000 bootstrap {t_boot:.2f}s, "
          f"T={fit['temperature']:.4f}")
    check("full-size synthetic fit converged interior",
          fit["optimizer_success"] and not fit["boundary_hit"])
    check("full-size default bootstrap settings",
          h3a["n_boot"] == cal.N_BOOTSTRAP and h3a["seed"] == cal.BOOTSTRAP_SEED)
    check("full-size bootstrap CIs finite",
          np.isfinite([h3a["nll"]["ci_low"], h3a["nll"]["ci_high"],
                       h3a["ece"]["ci_low"], h3a["ece"]["ci_high"]]).all())
    check("full-size synthetic NLL point inside CI",
          h3a["nll"]["ci_low"] <= h3a["nll"]["delta_point"] <= h3a["nll"]["ci_high"])
    check("runtime reasonable for CPU Colab", t_fit < 20 and t_boot < 60)


def test_stage7_reporting_helpers() -> None:
    print("\n== 10. Stage 7 classification, records and display tables ==")
    d = cal.classify_h3a_result(1.5, 0.02, False, -0.01, -0.02, -0.005)
    check("H3a classification passed",
          d["h3a_classification"] == "conditional fit-consistency check passed")
    check("H3a ECE classification improved", d["ece_classification"] == "improved")
    check("H3a near_one false", d["near_one"] is False)

    d = cal.classify_h3a_result(1.005, 0.02, False, -0.01, -0.02, -0.005)
    check("H3a near-one via |T-1|<=0.01",
          d["near_one"] and d["h3a_classification"] == "no evidence of miscalibration on validation")
    d = cal.classify_h3a_result(2.0, 5e-5, False, -0.01, -0.02, -0.005)
    check("H3a near-one via NLL improvement < 1e-4", d["near_one"])
    d = cal.classify_h3a_result(2.0, 0.02, False, -0.01, 0.01, 0.02)
    check("H3a ECE worsened classification", d["ece_classification"] == "worsened")
    d_flag = cal.classify_h3a_result(2.0, 0.02, True, -0.01, 0.01, 0.02)
    check("H3a diagnostic boundary_hit does not override interior decision",
          d_flag["h3a_classification"] == "conditional fit-consistency check passed"
          and d_flag["boundary_optimum"] is False)
    d = cal.classify_h3a_result(float("nan"), 0.02, False, -0.01, -0.02, 0.01)
    check("H3a non-finite T invalid",
          d["h3a_classification"] == "invalid temperature")
    check("H3a ECE no detectable change",
          d["ece_classification"] == "no detectable change")
    d = cal.classify_h3a_result(1.5, 0.02, False, 0.01, -0.02, -0.005)
    check("H3a inconclusive when NLL CI includes 0",
          d["h3a_classification"] == "inconclusive (conditional CI includes 0)")

    mb = {"n": 229, "nll": 0.5, "brier": 0.2, "ece15": 0.1, "ece10": 0.09, "ece20": 0.11,
          "mean_confidence": 0.8, "median_confidence": 0.85, "accuracy": 0.9,
          "macro_f1": 0.88, "macro_precision": 0.9, "macro_recall": 0.88, "weighted_f1": 0.89}
    ma = {**mb, "nll": 0.4, "brier": 0.19, "ece15": 0.08, "ece10": 0.07, "ece20": 0.09,
          "mean_confidence": 0.81}
    run = {
        "model": "scratchcnn", "seed": 0, "temperature": 1.5,
        "metrics_before": mb, "metrics_after": ma,
        "temperature_fit": {"boundary_hit": False},
        "crosscheck": {"t_logprob": 1.5000001, "rel_temperature_diff": 1e-7},
        "config_hash": "h0",
    }
    h3a = {"nll": {"delta_point": -0.1, "ci_low": -0.12, "ci_high": -0.08},
           "ece": {"delta_point": -0.02, "ci_low": -0.03, "ci_high": -0.01}}
    decision = cal.classify_h3a_result(1.5, 0.1, False, -0.08, -0.03, -0.01)
    rec = cal.calibration_record("scratchcnn_seed0", run, h3a, decision)
    check("calibration_record has 41 fields", len(rec) == 41)
    check("calibration_record deltas",
          approx(rec["nll_delta"], -0.1) and approx(rec["ece15_delta"], -0.02)
          and approx(rec["accuracy_change"], 0.0) and approx(rec["macro_f1_change"], 0.0))
    check("calibration_record classification fields",
          rec["h3a_classification"] == "conditional fit-consistency check passed"
          and rec["h3a_ece_classification"] == "improved" and rec["near_one"] is False)
    check("calibration_record cross-check fields",
          approx(rec["logprob_crosscheck_t"], 1.5000001) and approx(rec["logprob_rel_diff"], 1e-7))

    cal_rows, runs_stub = [], {}
    for model in ("scratchcnn", "resnet18"):
        for seed in (0, 1, 2):
            rid = f"{model}_seed{seed}"
            runs_stub[rid] = {"temperature_fit": {"grid_best_temperature": 1.5,
                                                   "abs_log_t_minus_grid": 1e-5}}
            cal_rows.append({
                "run_id": rid, "model": model, "seed": seed, "temperature": 1.5,
                "nll_before": 0.5 + 0.01 * seed, "nll_after": 0.4 + 0.01 * seed,
                "nll_delta": -0.1, "brier_before": 0.2, "brier_after": 0.19,
                "brier_delta": -0.01, "ece15_before": 0.1, "ece15_after": 0.08,
                "ece15_delta": -0.02, "ece10_before": 0.1, "ece10_after": 0.08,
                "ece20_before": 0.1, "ece20_after": 0.08,
                "accuracy_before": 0.9, "accuracy_after": 0.9, "accuracy_change": 0.0,
                "macro_f1_before": 0.88, "macro_f1_after": 0.88, "macro_f1_change": 0.0,
                "h3a_nll_delta_point": -0.1, "h3a_nll_ci_low": -0.12, "h3a_nll_ci_high": -0.08,
                "h3a_ece_delta_point": -0.02, "h3a_ece_ci_low": -0.03, "h3a_ece_ci_high": -0.01,
                "h3a_classification": "conditional fit-consistency check passed",
                "h3a_ece_classification": "improved", "logprob_rel_diff": 1e-7,
                "mean_conf_before": 0.8, "mean_conf_after": 0.81,
                "median_conf_before": 0.85, "median_conf_after": 0.86,
            })
    cal_df = pd.DataFrame(cal_rows)

    tbl = cal.calibration_comparison_table(cal_df)
    check("calibration_comparison_table shape", tbl.shape == (14, 5))
    check("calibration_comparison_table columns",
          list(tbl.columns) == ["Model", "Metric", "Before (mean ± SD)",
                                "After (mean ± SD)", "Delta (mean ± SD)"])
    check("calibration_comparison_table metrics complete",
          set(tbl["Metric"]) == {"NLL", "ECE15", "Multiclass Brier", "ECE10 (sensitivity)",
                                 "ECE20 (sensitivity)", "Accuracy", "Macro-F1"})
    nll_row = tbl[(tbl["Model"] == "ScratchCNN") & (tbl["Metric"] == "NLL")].iloc[0]
    check("calibration_comparison_table NLL mean ± SD",
          nll_row["Before (mean ± SD)"] == "0.5100 ± 0.0100"
          and nll_row["After (mean ± SD)"] == "0.4100 ± 0.0100"
          and nll_row["Delta (mean ± SD)"] == "-0.1000 ± 0.0000")
    acc_row = tbl[(tbl["Model"] == "ResNet-18") & (tbl["Metric"] == "Accuracy")].iloc[0]
    check("calibration_comparison_table accuracy invariance zero delta",
          acc_row["Delta (mean ± SD)"] == "+0.0000 ± 0.0000")

    h3a_tbl = cal.h3a_summary_table(cal_df, runs_stub)
    check("h3a_summary_table columns",
          {"run_id", "T*", "grid best T", "|logT - grid|", "cross-check rel. ΔT",
           "ΔNLL [95% CI]", "ΔECE [95% CI]", "H3a decision", "ECE decision"}
          <= set(h3a_tbl.columns))
    check("h3a_summary_table rows and CI format",
          len(h3a_tbl) == 6
          and h3a_tbl.iloc[0]["ΔNLL [95% CI]"] == "-0.1000 [-0.1200, -0.0800]"
          and h3a_tbl.iloc[0]["ΔECE [95% CI]"] == "-0.0200 [-0.0300, -0.0100]")

    sel_rows = []
    for model in ("scratchcnn", "resnet18"):
        for seed in (0, 1, 2):
            sel_rows.append({
                "run_id": f"{model}_seed{seed}", "model": model, "seed": seed,
                "confidence_type": "uncalibrated_max_softmax", "target_coverage": 0.8,
                "confidence_threshold": 0.5 + 0.01 * seed, "n_total": 229,
                "n_accepted": 186 + seed, "n_ties_at_threshold": 1 + seed,
                "actual_coverage": 0.81 + 0.001 * seed,
                "selective_accuracy": 0.9 + 0.01 * seed,
                "selective_risk": 0.1 - 0.01 * seed,
                "selective_macro_f1": 0.91 + 0.005 * seed,
                "full_coverage_accuracy": 0.88 + 0.002 * seed,
                "selective_gain": 0.02 + 0.008 * seed,
            })
    sel_df = pd.DataFrame(sel_rows)
    sel_tbl = cal.selective_display_table(sel_df, include_full_coverage=True)
    check("selective_display_table rows include model summaries", sel_tbl.shape[0] == 8)
    check("selective_display_table required columns",
          {"run_id", "τ", "Accepted", "Coverage", "Selective accuracy", "Selective risk",
           "Selective Macro-F1", "Full-coverage accuracy", "Selective gain",
           "Ties at τ"} == set(sel_tbl.columns))
    check("selective_display_table summary row formatted",
          "mean ± SD" in sel_tbl.iloc[6]["run_id"] and "±" in sel_tbl.iloc[6]["Coverage"])
    sel_tbl_sec = cal.selective_display_table(sel_df, include_full_coverage=False)
    check("selective_display_table secondary compact",
          len(sel_tbl_sec) == 8 and "Full-coverage accuracy" not in sel_tbl_sec.columns)

    aurc_rows = []
    for model in ("scratchcnn", "resnet18"):
        for seed in (0, 1, 2):
            aurc_rows.append({
                "run_id": f"{model}_seed{seed}", "model": model, "seed": seed,
                "aurc_prereg_primary": 0.05 + 0.001 * seed,
                "aurc_tie_aware_step_primary": 0.051 + 0.001 * seed,
                "aurc_prereg_calibrated": 0.04 + 0.001 * seed,
                "aurc_tie_aware_step_calibrated": 0.041 + 0.001 * seed,
                "n_unique_confidence_values": 200 + seed,
                "n_objects_in_ties": 4 + seed,
                "operating_coverage": 0.81, "operating_selective_risk": 0.1,
            })
    aurc_tbl = cal.aurc_display_table(pd.DataFrame(aurc_rows))
    check("aurc_display_table rows and columns",
          aurc_tbl.shape == (8, 9)
          and {"run_id", "AURC prereg (primary)", "AURC tie-aware (primary)",
               "AURC prereg (calibrated)", "AURC tie-aware (calibrated)",
               "Unique conf. values", "Objects in ties", "Coverage @ τ",
               "Selective risk @ τ"} == set(aurc_tbl.columns))

    runs_apc = {}
    run_ids = [f"{m}_seed{s}" for m in ("scratchcnn", "resnet18") for s in (0, 1, 2)]
    for idx, rid in enumerate(run_ids):
        runs_apc[rid] = {"operating_point": {"accepted_per_class": {
            name: (1 + idx + j) for j, name in enumerate(cal.CLASS_NAMES)}}}
    apc = cal.accepted_per_class_table(runs_apc, run_ids)
    check("accepted_per_class_table shape and values",
          apc.shape == (10, 6) and list(apc.index) == cal.CLASS_NAMES
          and int(apc["scratchcnn_seed0"].sum()) == sum(1 + j for j in range(10)))


def test_stage7_plots_synthetic() -> None:
    print("\n== 11. Stage 7 plotting helpers (synthetic, Agg backend) ==")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, run_ids = {}, []
    rel_rows, cal_rows = [], []
    for model in ("scratchcnn", "resnet18"):
        for seed in (0, 1, 2):
            rid = f"{model}_seed{seed}"
            run_ids.append(rid)
            for stage in ("baseline", "calibrated"):
                for b in range(15):
                    conf = 0.03 + 0.94 * b / 14
                    rel_rows.append({
                        "run_id": rid, "model": model, "seed": seed, "stage": stage,
                        "bin": b, "bin_lower": b / 15, "bin_upper": (b + 1) / 15,
                        "n": 10, "mean_confidence": conf + (0.02 if stage == "baseline" else 0.0),
                        "accuracy": min(1.0, conf + 0.01), "abs_gap": 0.01,
                    })
            cal_rows.append({"run_id": rid, "model": model, "seed": seed,
                             "ece15_before": 0.1 + 0.01 * seed,
                             "ece15_after": 0.05 + 0.005 * seed})
    rel_df = pd.DataFrame(rel_rows)
    cal_df = pd.DataFrame(cal_rows)
    fig = cal.plot_reliability_before_after(rel_df, cal_df)
    check("reliability figure has two panels", len(fig.axes) == 2)
    check("reliability panels show all seeds before/after",
          all(len(ax.lines) == 7 for ax in fig.axes)
          and all(ax.get_title().startswith(("ScratchCNN", "ResNet-18")) for ax in fig.axes))
    check("reliability annotations present", len(fig.axes[0].texts) == 1 and len(fig.axes[1].texts) == 1)
    plt.close(fig)
    try:
        cal.plot_reliability_before_after(rel_df.drop(columns=["accuracy"]))
        check("reliability plot rejects missing columns", False)
    except ValueError:
        check("reliability plot rejects missing columns", True)

    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    y_pred = np.arange(10)
    y_true = np.array([0, 1, 2, 3, 9, 5, 6, 7, 8, 0])
    curves = {}
    for seed in (0, 1, 2):
        for model, tag in (("scratchcnn", "a"), ("resnet18", "b")):
            rid = f"{model}_seed{seed}"
            curves[rid] = {"primary": cal.risk_coverage_curve(conf, y_pred, y_true)}
            runs[rid] = {
                "seed": seed, "model": model,
                "operating_point": {"actual_coverage": 0.8, "selective_risk": 0.2},
            }
    fig2 = cal.plot_risk_coverage(curves, runs, run_ids)
    check("risk-coverage figure has three seed panels", len(fig2.axes) == 3)
    check("risk-coverage panels compare two models with operating points",
          all(len(ax.lines) == 4 for ax in fig2.axes))
    plt.close(fig2)


def _synthetic_stage7_bundle(n_boot: int = 60, manifest_sha: str = "synthetic-manifest-sha256"):
    """Build a complete small-bootstrap synthetic Stage 7 bundle (no real data)."""
    n = 229
    rng_ids = np.random.default_rng(7)
    class_ids = rng_ids.permutation(np.arange(n) % 10)
    candidate_ids = [f"synth_{i:04d}" for i in range(n)]
    run_ids = [f"{m}_seed{s}" for m in ("scratchcnn", "resnet18") for s in (0, 1, 2)]
    runs: dict[str, dict] = {}
    baseline_rows, reliability_rows, calibration_rows = [], [], []
    sel_primary_rows, sel_secondary_rows, aurc_rows = [], [], []
    for rid in run_ids:
        model, seed_str = rid.rsplit("_seed", 1)
        seed = int(seed_str)
        rng = np.random.default_rng(1000 + seed * 17 + (0 if model == "scratchcnn" else 101))
        logits = rng.normal(0.0, 1.0, size=(n, 10))
        logits[np.arange(n), class_ids] += 1.2 if model == "scratchcnn" else 3.2
        probs = cal.softmax(logits)
        y_pred = probs.argmax(axis=1)
        df = pd.DataFrame({
            "candidate_id": candidate_ids, "y_true": class_ids, "y_pred": y_pred,
            "confidence": probs.max(axis=1),
            **{f"logits_{c}": logits[:, c] for c in range(10)},
            **{f"prob_{c}": probs[:, c] for c in range(10)},
            "seed": seed, "model": model, "checkpoint_epoch": 5,
        })
        baseline = cal.classification_metrics(class_ids, y_pred, probs)
        baseline_rows.append({"run_id": rid, "model": model, "seed": seed, **baseline})
        conf = probs.max(axis=1)
        correct = (y_pred == class_ids).astype(float)
        _, bins = cal.ece_bins(conf, correct, cal.ECE_BINS_PRIMARY)
        reliability_rows += [{"run_id": rid, "model": model, "seed": seed,
                              "stage": "baseline", **b} for b in bins]
        fit = cal.fit_temperature(logits, class_ids)
        T = float(fit["temperature"])
        probs_after = cal.apply_temperature(logits, T)
        metrics_after = cal.classification_metrics(class_ids, y_pred, probs_after)
        h3a = cal.conditional_h3a_bootstrap(
            logits, probs, y_pred, class_ids, T,
            n_bins=cal.ECE_BINS_PRIMARY, n_boot=n_boot, seed=cal.BOOTSTRAP_SEED,
        )
        decision = cal.classify_h3a_result(
            T, fit["nll_improvement"], fit["boundary_hit"],
            float(h3a["nll"]["ci_high"]), float(h3a["ece"]["ci_low"]),
            float(h3a["ece"]["ci_high"]),
        )
        _, bins_after = cal.ece_bins(probs_after.max(axis=1), correct, cal.ECE_BINS_PRIMARY)
        reliability_rows += [{"run_id": rid, "model": model, "seed": seed,
                              "stage": "calibrated", **b} for b in bins_after]
        r = {
            "run_id": rid, "model": model, "seed": seed, "df": df,
            "config_hash": f"synthetic-config-hash-{model}",
            "baseline": baseline, "baseline_probs": probs,
            "baseline_conf": conf, "baseline_correct": correct,
            "temperature_fit": fit, "temperature": T, "probs_after": probs_after,
            "metrics_before": baseline, "metrics_after": metrics_after,
            "conf_after": probs_after.max(axis=1), "correct": correct,
            "crosscheck": {"t_logprob": T, "rel_temperature_diff": 0.0},
            "h3a": h3a,
        }
        calibration_rows.append(cal.calibration_record(rid, r, h3a, decision))
        op = cal.selective_operating_point(conf, y_pred, class_ids, cal.TARGET_COVERAGE)
        op_sec = cal.selective_operating_point(
            probs_after.max(axis=1), y_pred, class_ids, cal.TARGET_COVERAGE
        )
        r["operating_point"], r["operating_point_secondary"] = op, op_sec
        sel_primary_rows.append({"run_id": rid, "model": model, "seed": seed,
                                 "confidence_type": "uncalibrated_max_softmax", **op})
        sel_secondary_rows.append({"run_id": rid, "model": model, "seed": seed,
                                   "confidence_type": "temperature_scaled_max_softmax",
                                   **op_sec})
        uniq_conf, uniq_counts = np.unique(conf, return_counts=True)
        aurc = {
            "run_id": rid, "model": model, "seed": seed,
            "aurc_prereg_primary": cal.aurc_prereg(conf, y_pred, class_ids),
            "aurc_tie_aware_step_primary": cal.aurc_tie_aware_step(conf, y_pred, class_ids),
            "aurc_prereg_calibrated": cal.aurc_prereg(probs_after.max(axis=1), y_pred, class_ids),
            "aurc_tie_aware_step_calibrated": cal.aurc_tie_aware_step(
                probs_after.max(axis=1), y_pred, class_ids
            ),
            "n_unique_confidence_values": int(len(uniq_conf)),
            "n_objects_in_ties": int(uniq_counts[uniq_counts > 1].sum()),
            "operating_threshold_tau": op["confidence_threshold"],
            "operating_coverage": op["actual_coverage"],
            "operating_selective_accuracy": op["selective_accuracy"],
            "operating_selective_risk": op["selective_risk"],
            "operating_threshold_tau_secondary": op_sec["confidence_threshold"],
            "operating_coverage_secondary": op_sec["actual_coverage"],
            "operating_selective_risk_secondary": op_sec["selective_risk"],
        }
        aurc_rows.append(aurc)
        r["aurc"] = aurc
        runs[rid] = r
    calibration_df = pd.DataFrame(calibration_rows)
    selective_primary_df = pd.DataFrame(sel_primary_rows)
    selective_secondary_df = pd.DataFrame(sel_secondary_rows)
    aurc_df = pd.DataFrame(aurc_rows)
    artifacts = cal.build_stage7_artifacts(
        run_ids, runs, calibration_df, selective_primary_df, selective_secondary_df,
        aurc_df, reliability_rows, manifest_sha,
        timestamp_utc="2026-12-20T00:00:00+00:00",
    )
    return {
        "run_ids": run_ids, "runs": runs, "artifacts": artifacts,
        "calibration_df": calibration_df,
        "selective_primary_df": selective_primary_df,
        "selective_secondary_df": selective_secondary_df,
        "aurc_df": aurc_df, "reliability_rows": reliability_rows,
        "manifest_sha": manifest_sha,
    }


def test_stage7_artifacts_and_final_audit() -> None:
    print("\n== 12. Stage 7 artifacts persistence and grouped final audit ==")
    bundle = _synthetic_stage7_bundle()
    artifacts = bundle["artifacts"]
    cal.validate_stage7_schema(artifacts)
    check("valid Stage 7 artifact schema passes", True)

    bad = json.loads(json.dumps(artifacts["decisions"]))
    del bad["runs"][bundle["run_ids"][0]]["temperature"]
    bad_artifacts = dict(artifacts)
    bad_artifacts["decisions"] = bad
    try:
        cal.validate_stage7_schema(bad_artifacts)
        check("schema rejects missing decision field", False)
    except ValueError as exc:
        check("schema rejects missing decision field", "missing fields" in str(exc))
    bad2 = dict(artifacts)
    bad2["calibration_metrics"] = artifacts["calibration_metrics"].copy()
    bad2["calibration_metrics"].loc[0, "nll_before"] = np.nan
    try:
        cal.validate_stage7_schema(bad2)
        check("schema rejects non-finite metric", False)
    except ValueError as exc:
        check("schema rejects non-finite metric", "non-finite" in str(exc))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cal_dir = root / "calibration"
        saved = cal.save_stage7_artifacts(artifacts, cal_dir)
        check("save_stage7_artifacts writes six files",
              set(saved) == {"decisions", "temperatures", "thresholds",
                             "calibration_metrics", "selective_metrics", "reliability_data"}
              and all(Path(p).exists() for p in saved.values()))
        check("canonical frozen decisions path is used",
              saved["decisions"] == cal_dir / "decisions.json")
        try:
            cal.save_stage7_artifacts(artifacts, cal_dir)
            check("save refuses to overwrite frozen decisions", False)
        except FileExistsError:
            check("save refuses to overwrite frozen decisions", True)
        check("guard leaves existing decisions file intact",
              json.loads((cal_dir / "decisions.json").read_text(encoding="utf-8"))["protocol_version"]
              == cal.PROTOCOL_VERSION)

        required_inputs = [root / "val_predictions.csv", root / "config.json",
                           root / "run_status.json", root / "val.csv"]
        audit = cal.run_final_audit(
            bundle["run_ids"], bundle["runs"], saved, cal_dir, required_inputs,
            root / "val.csv", bundle["manifest_sha"],
            environment={"python": "synthetic"}, raise_on_fail=False,
        )
        check("final audit passes on synthetic artifacts",
              audit["all_passed"] is True and audit["n_passed"] == audit["n_checks"] == 57)
        check("final audit preserves 54 original checks",
              audit["n_original_checks"] == 54
              and sum(1 for c in audit["checks"] if c["origin"] == "original_54") == 54)
        check("final audit has 10 non-empty groups",
              len(audit["groups"]) == 10
              and all(g["n_checks"] > 0 and g["passed"] for g in audit["groups"])
              and sum(g["n_checks"] for g in audit["groups"]) == 57)
        check("audit report file written and read-back verified",
              (cal_dir / "audit_report.json").exists() and audit["readback_verified"] is True)
        report_disk = json.loads((cal_dir / "audit_report.json").read_text(encoding="utf-8"))
        check("audit report on disk matches returned summary",
              report_disk["n_checks"] == 57 and report_disk["phone_test_used"] is False
              and set(report_disk["files_sha256"]) == set(saved))
        table = cal.audit_group_table(audit)
        check("audit_group_table compact 10-row summary",
              table.shape[0] == 10 and set(table["Status"]) == {"PASS"}
              and list(table.columns) == ["Group", "Checks", "Passed", "Status", "Failures"])
        det = cal.audit_details(audit, "4_temperature_scaling")
        check("audit_details filters by group key", len(det) == 6 and bool(det["Passed"].all()))
        det2 = cal.audit_details(audit, "Threshold correctness")
        check("audit_details filters by group label", len(det2) == 6 and bool(det2["Passed"].all()))
        check("audit_details returns all 57 checks by default", len(cal.audit_details(audit)) == 57)

        tampered_dir = root / "tampered"
        tampered_dir.mkdir()
        tampered = {}
        for key, path in saved.items():
            target = tampered_dir / Path(path).name
            target.write_bytes(Path(path).read_bytes())
            tampered[key] = target
        dec = json.loads(tampered["decisions"].read_text(encoding="utf-8"))
        rid0 = bundle["run_ids"][0]
        dec["runs"][rid0]["confidence_threshold_tau"] += 0.01
        tampered["decisions"].write_text(json.dumps(dec, indent=2), encoding="utf-8")
        audit_bad = cal.run_final_audit(
            bundle["run_ids"], bundle["runs"], tampered, tampered_dir, required_inputs,
            root / "val.csv", bundle["manifest_sha"], raise_on_fail=False,
        )
        bad_groups = {g["group"]: g for g in audit_bad["groups"]}
        check("tampered threshold fails threshold-correctness group",
              audit_bad["all_passed"] is False
              and bad_groups["6_threshold_correctness"]["passed"] is False)
        check("tampered threshold fails frozen-decisions consistency group",
              bad_groups["8_frozen_decisions"]["passed"] is False)
        failed_details = cal.audit_details(audit_bad, "6_threshold_correctness")
        check("failed group exposes concise failure details",
              len(failed_details) == 6
              and int((~failed_details["Passed"]).sum()) == 1
              and any("threshold equals 20th-percentile rule" in t
                      for t in failed_details.loc[~failed_details["Passed"], "Check"]))
        table_bad = cal.audit_group_table(audit_bad)
        check("audit_group_table shows FAIL status", "FAIL" in set(table_bad["Status"]))
        try:
            cal.run_final_audit(
                bundle["run_ids"], bundle["runs"], tampered, tampered_dir, required_inputs,
                root / "val.csv", bundle["manifest_sha"], raise_on_fail=True,
            )
            check("run_final_audit raises on failed checks by default", False)
        except AssertionError as exc:
            check("run_final_audit raises on failed checks by default",
                  "Final verification failed" in str(exc))


def test_selective_macro_f1_secondary() -> None:
    print("\n== 13. Selective Macro-F1 (pre-registered secondary H4 metric) ==")
    y_true = np.array([0, 0, 1, 2, 0, 1])
    y_pred = np.array([0, 1, 1, 2, 2, 1])
    accepted = np.array([True, True, True, True, False, False])
    # Accepted subset: class 0 F1 = 2/3, class 1 F1 = 2/3, class 2 F1 = 1,
    # other 7 fixed classes F1 = 0 -> macro-F1 = (2/3 + 2/3 + 1) / 10.
    expected_accepted = (2 / 3 + 2 / 3 + 1.0) / 10.0
    value = cal.selective_macro_f1(y_true, y_pred, accepted)
    check("selective macro-F1 hand value on accepted subset",
          approx(value, expected_accepted))

    all_mask = np.ones(len(y_true), dtype=bool)
    # All rows: class 0 F1 = 0.5, class 1 F1 = 0.8, class 2 F1 = 2/3.
    expected_all = (0.5 + 0.8 + 2 / 3) / 10.0
    check("selective macro-F1 hand value on full set",
          approx(cal.selective_macro_f1(y_true, y_pred, all_mask), expected_all))

    perm = np.array([5, 3, 0, 4, 1, 2])
    check("selective macro-F1 permutation invariant",
          approx(cal.selective_macro_f1(y_true[perm], y_pred[perm], accepted[perm]),
                 expected_accepted))

    empty = np.zeros(len(y_true), dtype=bool)
    check("selective macro-F1 empty accepted set -> NaN",
          math.isnan(cal.selective_macro_f1(y_true, y_pred, empty)))
    check("selective macro-F1 all-wrong accepted set -> 0.0 (not NaN)",
          cal.selective_macro_f1(np.array([0, 1]), np.array([1, 0]),
                                 np.array([True, True])) == 0.0)
    try:
        cal.selective_macro_f1(y_true, y_pred[:-1], accepted)
        check("selective macro-F1 rejects length mismatch", False)
    except ValueError:
        check("selective macro-F1 rejects length mismatch", True)

    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.2])
    yp = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    yt = np.array([0, 1, 2, 0, 4, 0, 6, 7, 9, 0])
    op = cal.selective_operating_point(conf, yp, yt, 0.80)
    mask = conf >= op["confidence_threshold"]
    check("selective operating point includes selective_macro_f1",
          "selective_macro_f1" in op
          and approx(op["selective_macro_f1"], cal.selective_macro_f1(yt, yp, mask)))
    check("selective operating point selective_macro_f1 is finite",
          math.isfinite(op["selective_macro_f1"]))
    perm_op = np.array([9, 0, 5, 1, 8, 2, 7, 3, 6, 4])
    op_perm = cal.selective_operating_point(conf[perm_op], yp[perm_op], yt[perm_op], 0.80)
    check("selective operating point macro-F1 permutation invariant",
          approx(op_perm["selective_macro_f1"], op["selective_macro_f1"]))


def test_boundary_optimum_refined() -> None:
    print("\n== 14. Refined boundary-optimum handling (Option A) ==")
    nll_ci_upper, ece_ci_low, ece_ci_high = -0.01, -0.02, -0.005
    cases = [
        ("exact lower boundary", 0.05, True, "lower_boundary", True),
        ("exact upper boundary", 50.0, True, "upper_boundary", True),
        ("interior close to lower boundary", 0.0505, False, "interior", False),
        ("interior close to upper boundary", 49.6, False, "interior", False),
        ("normal interior optimum", 1.5, False, "interior", False),
    ]
    for label, temperature, flag, exp_status, exp_boundary in cases:
        d = cal.classify_h3a_result(
            temperature, 0.02, flag, nll_ci_upper, ece_ci_low, ece_ci_high
        )
        check(f"{label}: boundary status", d["boundary_status"] == exp_status)
        check(f"{label}: boundary diagnostic flag",
              d["boundary_optimum"] is exp_boundary)
        check(f"{label}: pre-registered decision rule applied",
              d["h3a_classification"] == "conditional fit-consistency check passed")

    d_nan = cal.classify_h3a_result(
        float("nan"), 0.02, False, nll_ci_upper, ece_ci_low, ece_ci_high
    )
    check("non-finite result: invalid temperature",
          d_nan["h3a_classification"] == "invalid temperature"
          and d_nan["boundary_status"] == "invalid"
          and d_nan["boundary_optimum"] is False)
    d_inf = cal.classify_h3a_result(
        float("inf"), 0.02, False, nll_ci_upper, ece_ci_low, ece_ci_high
    )
    check("infinite result: invalid temperature",
          d_inf["h3a_classification"] == "invalid temperature"
          and d_inf["boundary_status"] == "invalid")
    for bad_T in (60.0, 0.01):
        d_bad = cal.classify_h3a_result(
            bad_T, 0.02, False, nll_ci_upper, ece_ci_low, ece_ci_high
        )
        check(f"out-of-bounds T={bad_T} is invalid temperature",
              d_bad["h3a_classification"] == "invalid temperature"
              and d_bad["boundary_status"] == "outside"
              and d_bad["boundary_optimum"] is False)

    # Numerical tolerance is the pre-registered optimizer tolerance (1e-8 in log T).
    tol = cal.TEMPERATURE_TOL
    check("boundary numerical tolerance == pre-registered TEMPERATURE_TOL (1e-8)",
          tol == 1e-8)
    check("lower bound within numerical tolerance -> lower_boundary",
          cal.temperature_boundary_status(0.05 * math.exp(0.5 * tol)) == "lower_boundary")
    check("lower bound just beyond tolerance -> interior",
          cal.temperature_boundary_status(0.05 * math.exp(2.0 * tol)) == "interior")
    check("upper bound within numerical tolerance -> upper_boundary",
          cal.temperature_boundary_status(50.0 * math.exp(-0.5 * tol)) == "upper_boundary")
    check("upper bound just beyond tolerance -> interior",
          cal.temperature_boundary_status(50.0 * math.exp(-2.0 * tol)) == "interior")

    # fit_temperature on exact boundary synthetic data.
    logits_bound = np.tile(np.array([3.0] + [0.0] * 9), (30, 1))
    fit_lo = cal.fit_temperature(logits_bound, np.zeros(30, dtype=int))
    fit_hi = cal.fit_temperature(logits_bound, np.ones(30, dtype=int))
    check("fit_temperature exact lower boundary detected",
          fit_lo["boundary_hit"] is True
          and cal.temperature_boundary_status(fit_lo["temperature"]) == "lower_boundary"
          and abs(fit_lo["log_temperature"] - math.log(0.05)) <= tol)
    check("fit_temperature exact upper boundary detected",
          fit_hi["boundary_hit"] is True
          and cal.temperature_boundary_status(fit_hi["temperature"]) == "upper_boundary"
          and abs(fit_hi["log_temperature"] - math.log(50.0)) <= tol)

    # Deterministic datasets whose exact optimum is strictly inside but within
    # < 0.01 log T of a bound (old wide band would have mislabelled them boundary).
    counts = np.array([6, 5, 4, 3, 2, 1, 1, 1, 1, 1], dtype=int)
    u = np.log(counts.astype(float))
    y_det = np.repeat(np.arange(10), counts)
    for label, t0 in (("fit interior close to lower bound", 0.0505),
                      ("fit interior close to upper bound", 49.6),
                      ("fit normal interior optimum", 3.0)):
        logits_det = np.tile(t0 * u, (len(y_det), 1))
        fit_det = cal.fit_temperature(logits_det, y_det)
        check(f"{label}: not flagged boundary", fit_det["boundary_hit"] is False)
        check(f"{label}: status interior",
              cal.temperature_boundary_status(fit_det["temperature"]) == "interior")
        check(f"{label}: T* accurate",
              abs(math.log(fit_det["temperature"]) - math.log(t0)) < 1e-4)


def main() -> int:
    t0 = time.time()
    test_softmax_and_probability_metrics()
    test_ece_bins_and_sensitivity()
    test_temperature_scaling()
    test_bootstrap_helpers()
    test_selective_prediction()
    test_risk_coverage_and_aurc()
    test_prediction_validation()
    test_atomic_writes()
    test_full_size_synthetic_workflow()
    test_stage7_reporting_helpers()
    test_stage7_plots_synthetic()
    test_stage7_artifacts_and_final_audit()
    test_selective_macro_f1_secondary()
    test_boundary_optimum_refined()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed in {time.time() - t0:.1f}s")
    if n_fail:
        print("FAILED CHECKS:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(" -", name, detail)
        return 1
    print("ALL CALIBRATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
