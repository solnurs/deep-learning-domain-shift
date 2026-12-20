"""Command-line entry point for the guarded evaluation pipeline (Stage 12).

Two dataset modes exist (see :mod:`src.evaluation.guards`):

``validation_dry_run`` (default)
    Re-runs deterministic inference on the 229 web-validation images for the six
    approved E0/E1 checkpoints, verifies agreement with the frozen validation
    artifacts, checks the frozen E2 reference and runs bootstrap smoke tests.
    Writes only under ``results/dry_run_validation/``.

``phone_final_evaluation`` (**NOT AUTHORIZED / NOT EXECUTED**)
    The single guarded final evaluation on ``data/test_phone/`` (200 photos).
    Requires all three: ``--i-authorize-phone-final-evaluation``, a user-supplied
    token in ``DSSC_PHONE_EVAL_AUTHORIZATION`` (never stored/logged), and an
    explicit ``--seed-policy``.  Requires non-empty output directories to be new.

Run the validation dry-run from the repository root:

    python3 -m src.evaluation.run_evaluation --mode validation_dry_run
"""
from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src import config as src_config
from src.evaluation import bootstrap, guards, inference, metrics as metrics_module, model_loader, protocol

DRY_RUN_PROB_TOL = 1e-3
DRY_RUN_LOGIT_TOL = 1e-3
DRY_RUN_METRIC_TOL = 1e-4
_FROZEN_COMPARE_METRICS = {
    "accuracy_before": ("baseline", "accuracy"),
    "macro_f1_before": ("baseline", "macro_f1"),
    "nll_before": ("baseline", "nll"),
    "nll_after": ("calibrated", "nll"),
    "ece15_before": ("baseline", "ece15"),
    "ece15_after": ("calibrated", "ece15"),
    "brier_before": ("baseline", "brier"),
    "brier_after": ("calibrated", "brier"),
    "accuracy_after": ("calibrated", "accuracy"),
    "macro_f1_after": ("calibrated", "macro_f1"),
}
_FROZEN_COMPARE_SELECTIVE = (
    "confidence_threshold", "n_accepted", "n_ties_at_threshold", "actual_coverage",
    "selective_accuracy", "selective_risk", "selective_gain", "selective_macro_f1",
    "full_coverage_accuracy", "aurc_prereg", "aurc_tie_aware_step",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def find_project_root(start: str | Path | None = None) -> Path:
    import os

    env_root = os.environ.get("DSSC_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "requirements.txt").exists() and (candidate / "src" / "config.py").exists():
            return candidate
    raise FileNotFoundError("could not locate the repository root (run from the repository root)")


def _pkg_version(name: str) -> str:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def environment_snapshot(device: str, batch_size: int) -> dict[str, Any]:
    return {
        "timestamp_utc": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": _pkg_version("scikit-learn"),
        "pillow": _pkg_version("pillow"),
        "device": str(device),
        "batch_size": int(batch_size),
        "protocol_id": protocol.PROTOCOL_ID,
        "seed_policy": protocol.SEED_POLICY,
        "seed_policy_status": protocol.SEED_POLICY_STATUS,
        "last_epoch_sensitivity_status": protocol.LAST_EPOCH_SENSITIVITY_STATUS,
        "specimen_cluster_sensitivity_status": protocol.SPECIMEN_CLUSTER_SENSITIVITY_STATUS,
        "e2_phone_evaluation_status": protocol.E2_PHONE_EVALUATION_STATUS,
        "phone_test_access_status": protocol.PHONE_TEST_ACCESS_STATUS,
    }


def _write_json(obj: Any, path: Path) -> Path:
    from src.train import atomic_write_json

    atomic_write_json(metrics_module._to_builtin(obj), path)
    return path


def _rel(path: str | Path, project_root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(project_root.resolve()))
    except ValueError:
        return Path(path).name


# ---------------------------------------------------------------------------
# Single-checkpoint deterministic inference + metrics
# ---------------------------------------------------------------------------

def evaluate_checkpoint(
    project_root: Path,
    request: guards.DatasetRequest,
    records: list[dict[str, Any]],
    run_id: str,
    params: dict[str, Any],
    *,
    checkpoint_kind: str = "best",
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Load one verified checkpoint, run inference and compute frozen-protocol metrics."""
    loaded = model_loader.load_e0_e1_model(project_root, run_id, checkpoint_kind=checkpoint_kind, device=device)
    transform = inference.build_eval_transform_for_protocol(loaded.preprocessing_id)
    dataset = inference.EvaluationImageDataset(records, transform, request)
    t0 = time.perf_counter()
    result = inference.run_inference(loaded.model, dataset, device=device, batch_size=batch_size)
    inference_seconds = float(time.perf_counter() - t0)
    frame = inference.build_prediction_frame(
        result, records, loaded,
        temperature=params["temperature"], threshold_tau=params["threshold_tau"],
        preprocessing_id=loaded.preprocessing_id,
    )
    validation_info = inference.validate_prediction_frame(
        frame, n_expected=len(records), temperature=params["temperature"], threshold_tau=params["threshold_tau"]
    )
    metrics = metrics_module.compute_prediction_metrics(
        frame, temperature=params["temperature"], threshold_tau=params["threshold_tau"],
        secondary_threshold_tau=params.get("secondary_temperature_scaled_tau"),
    )
    model_info = {
        "run_id": run_id, "model_id": loaded.model_name, "seed": loaded.seed,
        "checkpoint_kind": checkpoint_kind, "checkpoint_path": loaded.checkpoint_path,
        "checkpoint_sha256": loaded.checkpoint_sha256, "checkpoint_size_bytes": loaded.checkpoint_size_bytes,
        "checkpoint_epoch": loaded.checkpoint_epoch, "config_hash": loaded.config_hash,
        "dataset_version": loaded.dataset_version, "preprocessing_id": loaded.preprocessing_id,
        "n_parameters": loaded.n_parameters, "temperature": params["temperature"],
        "threshold_tau": params["threshold_tau"],
        "secondary_temperature_scaled_tau": params.get("secondary_temperature_scaled_tau"),
        "inference_seconds": inference_seconds,
        "prediction_validation": validation_info,
    }
    return {"frame": frame, "metrics": metrics, "model_info": model_info}


# ---------------------------------------------------------------------------
# Validation dry-run comparison against frozen artifacts
# ---------------------------------------------------------------------------

def compare_dry_run_with_frozen(
    project_root: Path,
    run_id: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Compare re-inferred validation predictions/metrics with the frozen Stage 6/7 artifacts."""
    frame = result["frame"]
    metrics = result["metrics"]
    frozen = pd.read_csv(project_root / "experiments" / "runs" / run_id / "val_predictions.csv")
    status = json.loads((project_root / "experiments" / "runs" / run_id / "run_status.json").read_text())
    cal_df = pd.read_csv(project_root / "experiments" / "calibration" / "calibration_metrics.csv")
    cal_row = cal_df[cal_df["run_id"] == run_id].iloc[0]
    sel_df = pd.read_csv(project_root / "experiments" / "calibration" / "selective_metrics.csv")
    sel_row = sel_df[(sel_df["run_id"] == run_id) & (sel_df["confidence_type"] == "uncalibrated_max_softmax")].iloc[0]

    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add("row count = 229", len(frame) == len(frozen) == protocol.EXPECTED_VAL_ROWS,
        f"pipeline={len(frame)}, frozen={len(frozen)}")
    add("image order matches frozen val_predictions", bool(np.array_equal(frame["image_id"].astype(str).to_numpy(),
                                                                            frozen["candidate_id"].astype(str).to_numpy())))
    add("true labels match frozen", bool(np.array_equal(frame["true_label"].to_numpy(int), frozen["y_true"].to_numpy(int))))
    n_pred_diff = int(np.sum(frame["predicted_label"].to_numpy(int) != frozen["y_pred"].to_numpy(int)))
    add("predicted labels identical to frozen (exact)", n_pred_diff == 0, f"differences={n_pred_diff}")
    logits_diff = float(np.max(np.abs(frame[[f"logits_{c}" for c in range(10)]].to_numpy(float)
                                   - frozen[[f"logits_{c}" for c in range(10)]].to_numpy(float))))
    probs_diff = float(np.max(np.abs(frame[[f"prob_{c}" for c in range(10)]].to_numpy(float)
                                  - frozen[[f"prob_{c}" for c in range(10)]].to_numpy(float))))
    conf_diff = float(np.max(np.abs(frame["confidence"].to_numpy(float) - frozen["confidence"].to_numpy(float))))
    add(f"logits max |diff| <= {DRY_RUN_LOGIT_TOL:g}", logits_diff <= DRY_RUN_LOGIT_TOL, f"max|diff|={logits_diff:.3e}")
    add(f"probabilities max |diff| <= {DRY_RUN_PROB_TOL:g}", probs_diff <= DRY_RUN_PROB_TOL, f"max|diff|={probs_diff:.3e}")
    add(f"confidence max |diff| <= {DRY_RUN_PROB_TOL:g}", conf_diff <= DRY_RUN_PROB_TOL, f"max|diff|={conf_diff:.3e}")
    add("checkpoint epoch matches frozen predictions",
        int(frame["checkpoint_epoch"].iloc[0]) == int(frozen["checkpoint_epoch"].iloc[0]) == int(status["best_epoch"]))

    metric_diffs: dict[str, float] = {}
    for frozen_col, (block, key) in _FROZEN_COMPARE_METRICS.items():
        expected = float(cal_row[frozen_col])
        actual = float(metrics[block][key])
        diff = abs(actual - expected)
        metric_diffs[frozen_col] = diff
        add(f"metric {frozen_col} matches frozen calibration_metrics.csv (<= {DRY_RUN_METRIC_TOL:g})",
            diff <= DRY_RUN_METRIC_TOL, f"pipeline={actual:.9f}, frozen={expected:.9f}, |diff|={diff:.3e}")

    # Cross-check against run_status.json
    for key, status_key in (("accuracy", "best_val_accuracy"), ("macro_f1", "best_val_macro_f1"), ("nll", "best_val_nll")):
        diff = abs(float(metrics["baseline"][key]) - float(status[status_key]))
        add(f"metric {key} matches run_status.json (<= {DRY_RUN_METRIC_TOL:g})", diff <= DRY_RUN_METRIC_TOL,
            f"|diff|={diff:.3e}")

    sel_primary = metrics["selective"]["primary"]
    for col in _FROZEN_COMPARE_SELECTIVE:
        expected = float(sel_row[col])
        actual = float(sel_primary[col])
        diff = abs(actual - expected)
        add(f"selective {col} matches frozen selective_metrics.csv (<= {DRY_RUN_METRIC_TOL:g})",
            diff <= DRY_RUN_METRIC_TOL, f"|diff|={diff:.3e}")
    # Invariants
    add("temperature invariant: accuracy/Macro-F1 change exactly 0",
        metrics["invariants"]["accuracy_change"] == 0.0 and metrics["invariants"]["macro_f1_change"] == 0.0)

    max_metric_diff = max(metric_diffs.values()) if metric_diffs else float("nan")
    return {
        "run_id": run_id,
        "status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
        "n_checks": len(checks),
        "n_failed": sum(1 for c in checks if not c["passed"]),
        "observed_max_abs_logit_diff": logits_diff,
        "observed_max_abs_prob_diff": probs_diff,
        "observed_max_abs_confidence_diff": conf_diff,
        "observed_max_abs_metric_diff": max_metric_diff,
        "tolerances": {"logit": DRY_RUN_LOGIT_TOL, "prob": DRY_RUN_PROB_TOL, "metric": DRY_RUN_METRIC_TOL},
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Bootstrap smoke check (synthetic arrays only)
# ---------------------------------------------------------------------------

def bootstrap_smoke_check() -> dict[str, Any]:
    """Deterministic synthetic checks that the bootstrap functions behave as specified."""
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. fast macro-F1 equals sklearn macro-F1 (zero_division=0) on a small synthetic case.
    # 200 synthetic samples = 20 per class (same size as the balanced phone design).
    y_true = np.tile(np.arange(10), 20)
    y_pred = y_true.copy()
    y_pred[1] = 0
    y_pred[3] = 2
    y_pred[5] = 9
    sk = float(f1_score(y_true, y_pred, labels=list(range(10)), average="macro", zero_division=0))
    add("fast macro-F1 matches sklearn macro-F1", abs(bootstrap.macro_f1(y_true, y_pred) - sk) < 1e-12,
        f"fast={bootstrap.macro_f1(y_true, y_pred):.12f}, sklearn={sk:.12f}")

    # 2. independent domain-drop bootstrap: validation perfect (F1=1), phone all-wrong (F1=0) -> D=1, CI=[1,1].
    val_runs = {f"{m}_seed{s}": (y_true, y_true) for m in protocol.MODEL_ORDER for s in protocol.SEEDS}
    phone_wrong = np.full_like(y_true, 0)
    # make every sample wrong: map each true class to a different class
    phone_wrong = (y_true + 1) % 10
    phone_runs = {k: (y_true, phone_wrong) for k in val_runs}
    model_runs = {m: [f"{m}_seed{s}" for s in protocol.SEEDS] for m in protocol.MODEL_ORDER}
    h1 = bootstrap.independent_bootstrap_domain_drop(val_runs, phone_runs, model_runs, n_boot=200, seed=2026)
    add("H1 synthetic: domain drop point = 1.0", abs(h1["models"]["scratchcnn"]["domain_drop"] - 1.0) < 1e-12)
    add("H1 synthetic: CI = [1.0, 1.0]", abs(h1["models"]["scratchcnn"]["ci_low"] - 1.0) < 1e-12
        and abs(h1["models"]["scratchcnn"]["ci_high"] - 1.0) < 1e-12)
    add("H1 synthetic: classification supported", h1["models"]["scratchcnn"]["classification"] == "supported")
    add("H1 synthetic: overall fully supported", h1["h1_overall"] == "fully supported")

    # 3. paired H2: model_a perfect, model_b all-wrong -> delta = 1, CI = [1, 1].
    phone_perfect = {f"resnet18_seed{s}": (y_true, y_true) for s in protocol.SEEDS}
    phone_bad = {f"scratchcnn_seed{s}": (y_true, phone_wrong) for s in protocol.SEEDS}
    h2 = bootstrap.paired_bootstrap_model_comparison({**phone_perfect, **phone_bad}, model_runs, n_boot=200, seed=2026)
    add("H2 synthetic: seed-averaged delta = 1.0", abs(h2["delta"] - 1.0) < 1e-12)
    add("H2 synthetic: CI = [1.0, 1.0]", abs(h2["ci_low"] - 1.0) < 1e-12 and abs(h2["ci_high"] - 1.0) < 1e-12)
    add("H2 synthetic: classification supported", h2["classification"] == "supported")
    add("H2 synthetic: deterministic (repeat identical)",
        bootstrap.paired_bootstrap_model_comparison({**phone_perfect, **phone_bad}, model_runs, n_boot=200, seed=2026)["ci_low"] == h2["ci_low"])

    # 4. H3b: zero temperature change delta (T=1, probs_after == probs_before) -> all deltas 0, CI includes 0.
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 10))
    y_true_200 = np.tile(np.arange(10), 20)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    h3b = bootstrap.paired_bootstrap_calibration_transfer(logits, probs, y_true_200, 1.0, n_boot=200, seed=2026)
    add("H3b synthetic: NLL delta 0, no detectable change",
        abs(h3b["nll"]["delta_point"]) < 1e-12 and h3b["nll"]["classification"] == "no detectable change")
    add("H3b synthetic: accuracy unchanged by construction", h3b["accuracy"]["unchanged_by_construction"] is True)

    # 5. H4: threshold 0 accepts everything -> selective gain 0 exactly, inconclusive.
    conf_all = np.full(len(y_true), 0.9)
    y_pred_by_run = {rid: y_pred for rid in phone_perfect.keys() | phone_bad.keys()}
    y_true_by_run = {rid: y_true for rid in y_pred_by_run}
    conf_by_run = {rid: conf_all for rid in y_pred_by_run}
    taus = {rid: 0.0 for rid in y_pred_by_run}
    h4 = bootstrap.paired_bootstrap_selective_gain(conf_by_run, y_true_by_run, y_pred_by_run, taus, model_runs, n_boot=200, seed=2026)
    add("H4 synthetic: full acceptance -> delta_SA = 0 for every model",
        abs(h4["models"]["scratchcnn"]["delta_sa"]) < 1e-12 and abs(h4["models"]["resnet18"]["delta_sa"]) < 1e-12)
    add("H4 synthetic: coverage = 1.0", abs(h4["models"]["resnet18"]["coverage_mean"] - 1.0) < 1e-12)
    add("H4 synthetic: inconclusive (CI includes 0)", h4["models"]["resnet18"]["classification"] == "inconclusive")
    # Degeneracy: threshold above every confidence -> coverage 0 -> not estimable.
    taus_high = {rid: 1.0 for rid in y_pred_by_run}
    h4_deg = bootstrap.paired_bootstrap_selective_gain(conf_by_run, y_true_by_run, y_pred_by_run, taus_high, model_runs, n_boot=200, seed=2026)
    add("H4 synthetic: observed coverage 0 -> degenerate / not estimable",
        h4_deg["models"]["resnet18"]["degeneracy"]["triggered"] is True
        and "not estimable" in h4_deg["models"]["resnet18"]["classification"])

    # 6. cluster bootstrap expands equal-size clusters and is deterministic.
    cluster_ids = np.repeat(np.arange(5), 4)
    expanded, info = bootstrap.cluster_expanded_index_matrix(cluster_ids, n_boot=50, seed=2026)
    same_cluster = all(
        all(len(set(block)) == 1 for block in (expanded[b].reshape(5, 4) // 4))
        for b in range(50)
    )
    add("cluster bootstrap: 5 clusters x 4 photos, whole clusters resampled",
        expanded.shape == (50, 20) and info == {"n_clusters": 5, "cluster_size": 4, "n_photos": 20} and same_cluster)

    passed = all(c["passed"] for c in checks)
    return {"status": "PASS" if passed else "FAIL", "n_checks": len(checks),
            "n_failed": sum(1 for c in checks if not c["passed"]), "checks": checks}


# ---------------------------------------------------------------------------
# Dry-run orchestration
# ---------------------------------------------------------------------------

def run_validation_dry_run(
    project_root: str | Path,
    *,
    predictions_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Execute the full validation-only dry-run (no phone-test access)."""
    root = Path(project_root)
    request = guards.resolve_dataset_request(root, guards.DatasetMode.VALIDATION_DRY_RUN)
    out_dirs = guards.resolve_output_dirs(root, guards.DatasetMode.VALIDATION_DRY_RUN,
                                          predictions_dir=predictions_dir, results_dir=results_dir)
    frozen_check = protocol.verify_frozen_artifacts(root)
    if not frozen_check["all_passed"]:
        raise protocol.FrozenArtifactError(f"frozen artifact verification failed: {frozen_check['mismatches'][:3]}")
    params = protocol.get_frozen_run_params(root)
    records, manifest_info = inference.load_eval_records(request, expected_rows=protocol.EXPECTED_VAL_ROWS)

    results_dir_p = guards.prepare_output_dir(out_dirs["results_dir"], root)
    predictions_dir_p = guards.prepare_output_dir(out_dirs["predictions_dir"], root)

    per_run_metrics: dict[str, Any] = {}
    per_run_models: dict[str, Any] = {}
    per_run_verification: dict[str, Any] = {}
    for run_id in protocol.RUN_IDS:
        result = evaluate_checkpoint(
            root, request, records, run_id, params[run_id],
            checkpoint_kind="best", device=device, batch_size=batch_size,
        )
        pred_path = predictions_dir_p / f"{run_id}.csv"
        inference.save_prediction_frame(result["frame"], pred_path)
        verification = compare_dry_run_with_frozen(root, run_id, result)
        per_run_metrics[run_id] = result["metrics"]
        per_run_models[run_id] = result["model_info"]
        per_run_verification[run_id] = verification

    clip_check = model_loader.verify_clip_frozen_reference(root)
    bootstrap_check = bootstrap_smoke_check()

    all_passed = (
        all(v["status"] == "PASS" for v in per_run_verification.values())
        and clip_check["status"] == "PASS"
        and bootstrap_check["status"] == "PASS"
        and frozen_check["all_passed"]
    )
    summary = {
        "mode": guards.DatasetMode.VALIDATION_DRY_RUN.value,
        "status": "PASS" if all_passed else "FAIL",
        "protocol_id": protocol.PROTOCOL_ID,
        "seed_policy_status": protocol.SEED_POLICY_STATUS,
        "dataset": guards.describe_dataset_request(request),
        "manifest_info": manifest_info,
        "frozen_artifact_verification": {
            "all_passed": frozen_check["all_passed"],
            "n_checked": frozen_check["n_checked"],
            "n_mismatches": frozen_check["n_mismatches"],
        },
        "models": per_run_models,
        "verification": per_run_verification,
        "clip_reference": clip_check,
        "bootstrap_smoke": bootstrap_check,
        "outputs": {
            "predictions_dir": _rel(predictions_dir_p, root),
            "results_dir": _rel(results_dir_p, root),
            "prediction_files": [f"{rid}.csv" for rid in protocol.RUN_IDS],
        },
        "environment": environment_snapshot(device, batch_size),
        "note": "Validation-only dry-run. No phone-test image was opened, decoded, hashed or evaluated.",
    }
    _write_json(per_run_metrics, results_dir_p / "validation_metrics.json")
    _write_json(summary, results_dir_p / "dry_run_verification.json")
    _write_json(
        {k: v for k, v in summary.items() if k not in ("verification", "clip_reference", "bootstrap_smoke")},
        results_dir_p / "run_metadata.json",
    )
    return summary


# ---------------------------------------------------------------------------
# Guarded phone final evaluation (NOT AUTHORIZED / NOT EXECUTED)
# ---------------------------------------------------------------------------

def _summarize_h3b_by_model(h3b_by_run: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model in protocol.MODEL_ORDER:
        runs = [f"{model}_seed{s}" for s in protocol.SEEDS]
        entry: dict[str, Any] = {}
        for metric in ("nll", "ece", "brier", "accuracy"):
            points = [float(h3b_by_run[r][metric]["delta_point"]) for r in runs]
            entry[metric] = {"mean_delta": float(np.mean(points)),
                             "sd_delta": float(np.std(points, ddof=1)),
                             "classifications": {r: h3b_by_run[r][metric]["classification"] for r in runs}}
        out[model] = entry
    return out


def evaluate_phone_predictions(
    project_root: Path,
    frames: Mapping[str, pd.DataFrame],
    params: Mapping[str, Mapping[str, Any]],
    *,
    specimen_labels: np.ndarray | None = None,
    include_sensitivity: bool = True,
    n_boot: int = protocol.N_BOOTSTRAP,
    seed: int = protocol.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run the pre-registered H1–H4 analyses on saved phone predictions (in memory).

    Used by the guarded phone mode; can also be tested with synthetic frames.
    """
    best_frames = {rid: frames[rid] for rid in protocol.RUN_IDS}
    for rid, frame in best_frames.items():
        if not np.array_equal(frame["image_id"].astype(str).to_numpy(),
                              best_frames[protocol.RUN_IDS[0]]["image_id"].astype(str).to_numpy()):
            raise ValueError("all phone prediction frames must share image order")

    val_runs, phone_runs = {}, {}
    for rid in protocol.RUN_IDS:
        v = pd.read_csv(project_root / "experiments" / "runs" / rid / "val_predictions.csv")
        val_runs[rid] = (v["y_true"].to_numpy(int), v["y_pred"].to_numpy(int))
        phone_runs[rid] = (best_frames[rid]["true_label"].to_numpy(int),
                           best_frames[rid]["predicted_label"].to_numpy(int))
    model_runs = {m: [f"{m}_seed{s}" for s in protocol.SEEDS] for m in protocol.MODEL_ORDER}

    results: dict[str, Any] = {"hypotheses": {}}
    h1 = bootstrap.independent_bootstrap_domain_drop(val_runs, phone_runs, model_runs, n_boot=n_boot, seed=seed)
    results["hypotheses"]["H1"] = h1

    h2 = bootstrap.paired_bootstrap_model_comparison(phone_runs, model_runs, n_boot=n_boot, seed=seed)
    results["hypotheses"]["H2"] = h2

    h3b_by_run = {}
    for rid in protocol.RUN_IDS:
        frame = best_frames[rid]
        logits = frame[[f"logits_{c}" for c in range(10)]].to_numpy(float)
        probs = frame[[f"prob_{c}" for c in range(10)]].to_numpy(float)
        h3b_by_run[rid] = bootstrap.paired_bootstrap_calibration_transfer(
            logits, probs, frame["true_label"].to_numpy(int), params[rid]["temperature"],
            n_boot=n_boot, seed=seed,
        )
    results["hypotheses"]["H3b"] = {"per_run": h3b_by_run, "by_model": _summarize_h3b_by_model(h3b_by_run)}

    y_true_map = {rid: best_frames[rid]["true_label"].to_numpy(int) for rid in protocol.RUN_IDS}
    y_pred_map = {rid: best_frames[rid]["predicted_label"].to_numpy(int) for rid in protocol.RUN_IDS}
    conf_map = {rid: best_frames[rid]["confidence"].to_numpy(float) for rid in protocol.RUN_IDS}
    tau_map = {rid: float(params[rid]["threshold_tau"]) for rid in protocol.RUN_IDS}
    h4_primary = bootstrap.paired_bootstrap_selective_gain(
        conf_map, y_true_map, y_pred_map, tau_map, model_runs,
        n_boot=n_boot, seed=seed, confidence_type="uncalibrated_max_softmax (primary)",
    )
    cal_conf_map = {rid: best_frames[rid]["calibrated_confidence"].to_numpy(float) for rid in protocol.RUN_IDS}
    sec_tau_map = {rid: float(params[rid]["secondary_temperature_scaled_tau"]) for rid in protocol.RUN_IDS}
    h4_secondary = bootstrap.paired_bootstrap_selective_gain(
        cal_conf_map, y_true_map, y_pred_map, sec_tau_map, model_runs,
        n_boot=n_boot, seed=seed, confidence_type="temperature_scaled_max_softmax (secondary)",
    )
    results["hypotheses"]["H4"] = {"primary": h4_primary, "secondary": h4_secondary}

    if include_sensitivity and specimen_labels is not None:
        labels = np.asarray(specimen_labels).reshape(-1)
        h1_cluster = bootstrap.independent_bootstrap_domain_drop(
            val_runs, phone_runs, model_runs, n_boot=n_boot, seed=seed, cluster_labels=labels
        )
        h2_cluster = bootstrap.paired_bootstrap_model_comparison(
            phone_runs, model_runs, n_boot=n_boot, seed=seed, cluster_labels=labels
        )
        h4_cluster = bootstrap.paired_bootstrap_selective_gain(
            conf_map, y_true_map, y_pred_map, tau_map, model_runs, n_boot=n_boot, seed=seed,
            cluster_labels=labels, confidence_type="uncalibrated_max_softmax (primary)",
        )
        results["sensitivity_specimen_cluster"] = {
            "H1": h1_cluster, "H2": h2_cluster, "H4_primary": h4_cluster,
            "note": "secondary sensitivity only; photo-level bootstrap remains primary",
        }
    return results


def last_epoch_validation_runs(
    project_root: str | Path,
    *,
    params: Mapping[str, Mapping[str, Any]] | None = None,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate the six last_checkpoint.pt files on web validation only (no phone access).

    Verifies that each last-epoch validation Macro-F1 reproduces the epoch-5 value
    stored in the frozen ``history.csv`` and returns per-image predictions for the
    pre-registered last-epoch sensitivity analysis.
    """
    root = Path(project_root)
    request = guards.resolve_dataset_request(root, guards.DatasetMode.VALIDATION_DRY_RUN)
    records, _ = inference.load_eval_records(request, expected_rows=protocol.EXPECTED_VAL_ROWS)
    run_params = params if params is not None else protocol.get_frozen_run_params(root)
    out: dict[str, Any] = {}
    for run_id in protocol.RUN_IDS:
        res = evaluate_checkpoint(root, request, records, run_id, run_params[run_id],
                                  checkpoint_kind="last", device=device, batch_size=batch_size)
        frame = res["frame"]
        hist = pd.read_csv(root / "experiments" / "runs" / run_id / "history.csv")
        epoch5 = hist[hist["epoch"] == 5]
        if len(epoch5) != 1:
            raise inference.EvaluationDataError(f"history.csv for {run_id} has no unique epoch 5 row")
        hist_f1 = float(epoch5.iloc[0]["val_macro_f1"])
        actual_f1 = float(res["metrics"]["baseline"]["macro_f1"])
        diff = abs(actual_f1 - hist_f1)
        out[run_id] = {
            "y_true": frame["true_label"].to_numpy(int),
            "y_pred": frame["predicted_label"].to_numpy(int),
            "val_macro_f1": actual_f1,
            "history_epoch5_val_macro_f1": hist_f1,
            "abs_diff_history": diff,
            "matches_history_epoch5": diff <= 1e-9,
            "weights_identical_to_best": protocol.LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS[run_id],
            "model_info": res["model_info"],
        }
    return out


def last_epoch_sensitivity_analysis(
    val_last_runs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    phone_last_runs: Mapping[str, tuple[np.ndarray, np.ndarray]],
    model_runs: Mapping[str, Sequence[str]],
    *,
    n_boot: int = protocol.N_BOOTSTRAP,
    seed: int = protocol.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Pre-registered H1 selection-optimism sensitivity with the last-epoch checkpoint.

    Same independent bootstrap and Macro-F1 protocol as the primary H1, computed
    with the last-epoch (epoch 5) checkpoint predictions on both validation and
    phone photos instead of the best-validation checkpoint.
    """
    result = bootstrap.independent_bootstrap_domain_drop(
        val_last_runs, phone_last_runs, model_runs, n_boot=n_boot, seed=seed
    )
    return {
        "name": "H1_selection_optimism_sensitivity_last_epoch",
        "status": "secondary_sensitivity",
        "note": (
            "Pre-registered sensitivity analysis (preregistration Section 4 secondary analysis 2): "
            "same independent bootstrap and Macro-F1 protocol using the last-epoch (epoch 5) "
            "checkpoint instead of the best-validation checkpoint. Does not replace primary H1."
        ),
        **{k: v for k, v in result.items() if k != "hypothesis"},
    }


def run_phone_final_evaluation(
    project_root: str | Path,
    *,
    i_authorize_phone_final_evaluation: bool,
    seed_policy: str | None,
    predictions_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    device: str = "cpu",
    batch_size: int = 32,
    include_last_epoch_sensitivity: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Guarded single final evaluation.  NOT AUTHORIZED — requires user approval to run."""
    root = Path(project_root)
    # Capture the authorization decision before any dataset path is touched.
    guards.check_phone_authorization(i_authorize_phone_final_evaluation, env=env)
    request = guards.resolve_dataset_request(
        root, guards.DatasetMode.PHONE_FINAL_EVALUATION,
        i_authorize_phone_final_evaluation=i_authorize_phone_final_evaluation,
        seed_policy=seed_policy, env=env,
    )
    out_dirs = guards.resolve_output_dirs(root, guards.DatasetMode.PHONE_FINAL_EVALUATION,
                                          predictions_dir=predictions_dir, results_dir=results_dir)
    frozen_check = protocol.verify_frozen_artifacts(root)
    if not frozen_check["all_passed"]:
        raise protocol.FrozenArtifactError(f"frozen artifact verification failed: {frozen_check['mismatches'][:3]}")
    params = protocol.get_frozen_run_params(root)
    # The phone manifest hash differs from the frozen evaluation artifacts map, so it is
    # verified inside load_eval_records against TEST_PHONE_MANIFEST_SHA256.
    records, manifest_info = inference.load_eval_records(
        request, expected_rows=protocol.EXPECTED_PHONE_ROWS, verify_manifest_hash=True
    )
    results_dir_p = guards.prepare_output_dir(out_dirs["results_dir"], root)
    predictions_dir_p = guards.prepare_output_dir(out_dirs["predictions_dir"], root)

    frames: dict[str, pd.DataFrame] = {}
    metrics_by_run: dict[str, Any] = {}
    model_info: dict[str, Any] = {}
    for run_id in protocol.RUN_IDS:
        result = evaluate_checkpoint(root, request, records, run_id, params[run_id],
                                     checkpoint_kind="best", device=device, batch_size=batch_size)
        inference.save_prediction_frame(result["frame"], predictions_dir_p / f"{run_id}.csv")
        frames[run_id] = result["frame"]
        metrics_by_run[run_id] = result["metrics"]
        model_info[run_id] = result["model_info"]

    last_sensitivity: dict[str, Any] | None = None
    if include_last_epoch_sensitivity:
        last_val = last_epoch_validation_runs(root, params=params, device=device, batch_size=batch_size)
        model_runs = {m: [f"{m}_seed{s}" for s in protocol.SEEDS] for m in protocol.MODEL_ORDER}
        phone_last_runs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        last_model_info: dict[str, Any] = {}
        for run_id in protocol.RUN_IDS:
            y_true_phone = frames[run_id]["true_label"].to_numpy(int)
            if protocol.LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS[run_id]:
                # Identical weights to best_model.pt (best_epoch == 5): reuse the best
                # predictions; no artificial duplicate inference is created.
                phone_last_runs[run_id] = (y_true_phone, frames[run_id]["predicted_label"].to_numpy(int))
                last_model_info[run_id] = {
                    "weights_identical_to_best": True,
                    "reused_best_predictions": True,
                    "reason": "last_checkpoint state_dict is identical to best_model.pt (best_epoch = 5)",
                }
            else:
                res = evaluate_checkpoint(root, request, records, run_id, params[run_id],
                                          checkpoint_kind="last", device=device, batch_size=batch_size)
                inference.save_prediction_frame(res["frame"], predictions_dir_p / f"{run_id}_last.csv")
                phone_last_runs[run_id] = (y_true_phone, res["frame"]["predicted_label"].to_numpy(int))
                last_model_info[run_id] = {
                    **res["model_info"],
                    "weights_identical_to_best": False,
                    "reused_best_predictions": False,
                    "history_check": {k: v for k, v in last_val[run_id].items() if k not in ("y_true", "y_pred", "model_info")},
                }
        val_last_runs = {rid: (v["y_true"], v["y_pred"]) for rid, v in last_val.items()}
        last_sensitivity = {
            "validation_history_check": {
                rid: {k: v for k, v in info.items() if k not in ("y_true", "y_pred", "model_info")}
                for rid, info in last_val.items()
            },
            "model_info": last_model_info,
            "h1_sensitivity": last_epoch_sensitivity_analysis(val_last_runs, phone_last_runs, model_runs),
        }

    specimen_labels = np.array([str(rec["specimen_id"]) for rec in records])
    hypotheses = evaluate_phone_predictions(root, frames, params, specimen_labels=specimen_labels)
    summary = {
        "mode": guards.DatasetMode.PHONE_FINAL_EVALUATION.value,
        "status": "COMPLETED",
        "protocol_id": protocol.PROTOCOL_ID,
        "seed_policy": seed_policy,
        "seed_policy_status_at_run": protocol.SEED_POLICY_STATUS,
        "dataset": guards.describe_dataset_request(request),
        "manifest_info": manifest_info,
        "frozen_artifact_verification": {
            "all_passed": frozen_check["all_passed"], "n_checked": frozen_check["n_checked"],
        },
        "models": model_info,
        "metrics_by_run": metrics_by_run,
        "hypotheses": hypotheses,
        "last_epoch_sensitivity": last_sensitivity,
        "outputs": {
            "predictions_dir": _rel(predictions_dir_p, root),
            "results_dir": _rel(results_dir_p, root),
            "prediction_files": sorted(p.name for p in predictions_dir_p.glob("*.csv")),
        },
        "environment": environment_snapshot(device, batch_size),
    }
    _write_json(metrics_by_run, results_dir_p / "phone_metrics.json")
    _write_json(summary, results_dir_p / "final_evaluation_results.json")
    _write_json({k: v for k, v in summary.items() if k not in ("hypotheses", "metrics_by_run", "last_epoch_sensitivity")},
                results_dir_p / "run_metadata.json")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Guarded evaluation pipeline (Stage 12)")
    parser.add_argument("--mode", default=guards.DEFAULT_DATASET_MODE.value,
                        choices=[m.value for m in guards.DatasetMode],
                        help="dataset mode (default: validation_dry_run)")
    parser.add_argument("--predictions-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--i-authorize-phone-final-evaluation", action="store_true", default=False,
                        help="explicit opt-in flag required for phone_final_evaluation")
    parser.add_argument("--seed-policy", default=None,
                        help="explicit seed policy required for phone_final_evaluation (approved: seed_averaged_metrics; no default)")
    parser.add_argument("--include-last-epoch-sensitivity", action="store_true", default=False,
                        help="phone mode only: run the approved last-epoch sensitivity analysis (reuses best predictions where weights are identical)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    root = find_project_root()
    mode = guards.parse_dataset_mode(args.mode)
    request = guards.resolve_dataset_request(
        root, mode,
        i_authorize_phone_final_evaluation=args.i_authorize_phone_final_evaluation,
        seed_policy=args.seed_policy,
    )
    info = guards.describe_dataset_request(request)
    print(f"Selected dataset mode: {info['mode']}")
    print(f"Dataset manifest: {info['manifest_path']} | phone_test_accessed={info['phone_test_accessed']}")
    if args.include_last_epoch_sensitivity and mode is not guards.DatasetMode.PHONE_FINAL_EVALUATION:
        raise guards.GuardError("--include-last-epoch-sensitivity is only valid in phone_final_evaluation mode")
    if mode is guards.DatasetMode.VALIDATION_DRY_RUN:
        summary = run_validation_dry_run(
            root, predictions_dir=args.predictions_dir, results_dir=args.results_dir,
            device=args.device, batch_size=args.batch_size,
        )
        print(f"Validation dry-run status: {summary['status']}")
        print(f"Predictions: {summary['outputs']['predictions_dir']} | Results: {summary['outputs']['results_dir']}")
        return 0 if summary["status"] == "PASS" else 1

    summary = run_phone_final_evaluation(
        root,
        i_authorize_phone_final_evaluation=args.i_authorize_phone_final_evaluation,
        seed_policy=args.seed_policy,
        predictions_dir=args.predictions_dir, results_dir=args.results_dir,
        device=args.device, batch_size=args.batch_size,
        include_last_epoch_sensitivity=args.include_last_epoch_sensitivity,
    )
    print(f"Phone final evaluation status: {summary['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
