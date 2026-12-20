"""Technical checks for the Stage 12 guarded evaluation pipeline.

Run from the repository root:  python3 tests/test_evaluation_pipeline.py

All fixtures are synthetic temporary files.  The real phone test directory is
never listed, read, hashed or evaluated; guard tests use temporary project roots
only and path-level checks.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src import calibration
from src.evaluation import (
    bootstrap,
    guards,
    inference,
    metrics as metrics_module,
    model_loader,
    protocol,
    run_evaluation,
)
from src.models import ScratchCNN

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    print(("PASS " if condition else "FAIL ") + name + (f" | {detail}" if detail else ""))


def expect_raises(name: str, exc_type, fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        check(name, True, type(exc).__name__)
    except Exception as exc:  # noqa: BLE001
        check(name, False, f"unexpected {type(exc).__name__}: {exc}")
    else:
        check(name, False, "no exception raised")


# ---------------------------------------------------------------------------
# Guard tests
# ---------------------------------------------------------------------------

def test_guards() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dssc_eval_guards_"))
    try:
        root = tmp / "proj"
        (root / "data" / "manifests").mkdir(parents=True)
        (root / "data" / "manifests" / "val.csv").write_text("candidate_id,class_id,class_name,view_path\n", encoding="utf-8")
        (root / "src").mkdir(parents=True)
        (root / "src" / "config.py").write_text("", encoding="utf-8")
        (root / "requirements.txt").write_text("", encoding="utf-8")

        check("default dataset mode is validation_dry_run",
              guards.DEFAULT_DATASET_MODE is guards.DatasetMode.VALIDATION_DRY_RUN)
        check("parse valid validation mode",
              guards.parse_dataset_mode("validation_dry_run") is guards.DatasetMode.VALIDATION_DRY_RUN)
        check("parse valid phone mode",
              guards.parse_dataset_mode("phone_final_evaluation") is guards.DatasetMode.PHONE_FINAL_EVALUATION)
        expect_raises("invalid dataset mode rejected", guards.GuardError, guards.parse_dataset_mode, "test")
        expect_raises("empty dataset mode rejected", guards.GuardError, guards.parse_dataset_mode, "")
        expect_raises("phone-ish mode value rejected", guards.GuardError, guards.parse_dataset_mode, "phone")

        # Lexical phone path checks (no filesystem access).
        check("phone path lexical detection (component)",
              guards.is_phone_test_path(root / "data" / "test_phone" / "x.jpg", root) is True)
        check("phone directory lexical detection",
              guards.is_phone_test_path(root / "data" / "test_phone", root) is True)
        check("nested test_phone component rejected",
              guards.is_phone_test_path(root / "tmp" / "test_phone" / "a.png", root) is True)
        check("'test_phoneish' is not a phone component",
              guards.is_phone_test_path(root / "data" / "test_phoneish" / "a.png", root) is False)
        check("normal validation path is allowed",
              guards.is_phone_test_path(root / "data" / "manifests" / "val.csv", root) is False)
        expect_raises("assert_validation_path_allowed rejects phone path",
                      guards.GuardError, guards.assert_validation_path_allowed,
                      root / "data" / "test_phone" / "x.jpg", root)

        # Symlink rejection in validation mode (target is synthetic, not the real phone dir).
        real_file = root / "data" / "manifests" / "val.csv"
        link = root / "data" / "manifests" / "link.csv"
        link.symlink_to(real_file)
        expect_raises("symlink rejected in validation mode",
                      guards.GuardError, guards.assert_validation_path_allowed, link, root)
        link.unlink()

        # Default validation request.
        req = guards.resolve_dataset_request(root)
        check("default request mode validation", req.mode is guards.DatasetMode.VALIDATION_DRY_RUN)
        check("default validation manifest path", req.manifest_path == Path(os.path.abspath(root / "data" / "manifests" / "val.csv")))
        check("default validation request not phone", req.is_phone_final is False)
        desc = guards.describe_dataset_request(req)
        check("describe request reports phone_test_accessed=False", desc["phone_test_accessed"] is False)
        check("describe request has no absolute project path", "/Users/" not in json.dumps(desc))

        # Phone mode: authorization is required before any path is returned.
        fake_env = {}
        expect_raises("phone mode without flag rejected", guards.GuardError,
                      guards.resolve_dataset_request, root, "phone_final_evaluation",
                      i_authorize_phone_final_evaluation=False, seed_policy="seed_averaged_metrics", env=fake_env)
        expect_raises("phone mode with flag but no token rejected", guards.GuardError,
                      guards.resolve_dataset_request, root, "phone_final_evaluation",
                      i_authorize_phone_final_evaluation=True, seed_policy="seed_averaged_metrics", env=fake_env)
        expect_raises("phone mode with short token rejected", guards.GuardError,
                      guards.resolve_dataset_request, root, "phone_final_evaluation",
                      i_authorize_phone_final_evaluation=True, seed_policy="seed_averaged_metrics",
                      env={guards.PHONE_AUTHORIZATION_ENV_VAR: "short"})
        long_env = {guards.PHONE_AUTHORIZATION_ENV_VAR: "synthetic-test-token-value"}
        expect_raises("phone mode without seed policy rejected", guards.GuardError,
                      guards.resolve_dataset_request, root, "phone_final_evaluation",
                      i_authorize_phone_final_evaluation=True, seed_policy=None, env=long_env)
        expect_raises("phone mode with unknown seed policy rejected", guards.GuardError,
                      guards.resolve_dataset_request, root, "phone_final_evaluation",
                      i_authorize_phone_final_evaluation=True, seed_policy="pick_best_seed", env=long_env)
        phone_req = guards.resolve_dataset_request(root, "phone_final_evaluation",
                                                   i_authorize_phone_final_evaluation=True,
                                                   seed_policy="seed_averaged_metrics", env=long_env)
        check("authorized phone request resolves to tmp project phone root (no filesystem access)",
              phone_req.dataset_root == Path(os.path.abspath(root / "data" / "test_phone")) and phone_req.is_phone_final)
        check("authorization token value is not included in request description",
              "synthetic-test-token-value" not in json.dumps(guards.describe_dataset_request(phone_req)))

        # Validation request fails closed when the manifest is absent.
        empty_root = tmp / "empty_proj"
        empty_root.mkdir()
        expect_raises("validation request fails closed when manifest missing", guards.GuardError,
                      guards.resolve_dataset_request, empty_root)

        # Output directory guards.
        out_ok = guards.resolve_output_dirs(root, "validation_dry_run")
        check("validation dry-run defaults under results/dry_run_validation",
              str(out_ok["results_dir"]).endswith("results/dry_run_validation")
              and out_ok["predictions_dir"] == out_ok["results_dir"] / "predictions")
        expect_raises("validation dry-run refuses repository predictions/ dir", guards.GuardError,
                      guards.resolve_output_dirs, root, "validation_dry_run",
                      predictions_dir=root / "predictions")
        expect_raises("validation dry-run refuses results path inside predictions/", guards.GuardError,
                      guards.resolve_output_dirs, root, "validation_dry_run",
                      results_dir=root / "predictions" / "x")
        expect_raises("validation dry-run refuses phone_final name", guards.GuardError,
                      guards.resolve_output_dirs, root, "validation_dry_run",
                      results_dir=root / "results" / "phone_final_x")
        expect_raises("validation dry-run refuses output in phone test path", guards.GuardError,
                      guards.resolve_output_dirs, root, "validation_dry_run",
                      results_dir=root / "data" / "test_phone" / "out")
        expect_raises("phone mode refuses dry-run output dir", guards.GuardError,
                      guards.resolve_output_dirs, root, "phone_final_evaluation",
                      results_dir=root / "results" / "dry_run_validation" / "x")
        expect_raises("phone mode refuses output in phone test dir", guards.GuardError,
                      guards.resolve_output_dirs, root, "phone_final_evaluation",
                      predictions_dir=root / "data" / "test_phone" / "x")
        ph_out = guards.resolve_output_dirs(root, "phone_final_evaluation")
        check("phone mode defaults to predictions/ and results/final_phone_evaluation",
              ph_out["predictions_dir"] == Path(os.path.abspath(root / "predictions"))
              and ph_out["results_dir"] == Path(os.path.abspath(root / "results" / "final_phone_evaluation")))

        # prepare_output_dir: create empty, refuse non-empty.
        d = guards.prepare_output_dir(root / "results" / "dry_run_validation", root)
        check("prepare_output_dir creates empty dir", d.is_dir() and not any(d.iterdir()))
        (d / "file.txt").write_text("x", encoding="utf-8")
        expect_raises("prepare_output_dir refuses non-empty dir (no overwrite)", guards.GuardError,
                      guards.prepare_output_dir, d, root)

        # Guard checks must not require phone directory existence (tmp has no data/test_phone dir).
        check("tmp project has no real phone directory", not (root / "data" / "test_phone").exists())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Model loader tests
# ---------------------------------------------------------------------------

def _make_synthetic_checkpoint(tmp: Path, model_name: str = "scratchcnn", seed: int = 0,
                               num_classes: int = 10, epoch: int = 5,
                               payload_overrides: dict | None = None,
                               state_from: str | None = None) -> dict:
    model = ScratchCNN(num_classes=num_classes)
    torch.manual_seed(123)
    # Randomise slightly so the state dict is not all defaults.
    with torch.no_grad():
        for param in model.parameters():
            param.add_(0.01 * torch.randn_like(param))
    state_dict = model.state_dict()
    payload = {
        "model": model_name,
        "seed": seed,
        "epoch": epoch,
        "val_macro_f1": 0.5,
        "config_hash": protocol.CONFIG_HASHES[model_name],
        "dataset_version": protocol.DATASET_VERSION,
        "model_state_dict": state_dict,
    }
    if payload_overrides:
        payload.update(payload_overrides)
    rel = f"experiments/runs/{model_name}_seed{seed}/best_model.pt"
    path = tmp / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return {
        "model": model_name,
        "seed": seed,
        "config_hash": protocol.CONFIG_HASHES[model_name],
        "checkpoints": {
            "best": {
                "path": rel,
                "sha256": protocol.sha256_file(path),
                "size_bytes": path.stat().st_size,
                "epoch_key": "epoch",
                "epoch": epoch,
            }
        },
    }


def test_model_loader() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dssc_eval_ckpt_"))
    try:
        entry = _make_synthetic_checkpoint(tmp)
        loaded = model_loader.load_e0_e1_model(tmp, "scratchcnn_seed0", "best", device="cpu", expected_entry=entry)
        check("synthetic checkpoint loads and verifies", loaded.run_id == "scratchcnn_seed0"
              and loaded.checkpoint_epoch == 5 and loaded.n_parameters == protocol.EXPECTED_PARAM_COUNTS["scratchcnn"])
        check("loaded model is in eval mode and produces (1,10)", loaded.model.training is False
              and tuple(loaded.model(torch.zeros(1, 3, 224, 224)).shape) == (1, 10))

        bad = json.loads(json.dumps(entry))
        bad["checkpoints"]["best"]["sha256"] = "0" * 64
        expect_raises("checkpoint SHA-256 mismatch rejected", model_loader.ModelVerificationError,
                      model_loader.load_e0_e1_model, tmp, "scratchcnn_seed0", "best", "cpu", bad)
        bad2 = json.loads(json.dumps(entry))
        bad2["checkpoints"]["best"]["size_bytes"] = 1
        expect_raises("checkpoint size mismatch rejected", model_loader.ModelVerificationError,
                      model_loader.load_e0_e1_model, tmp, "scratchcnn_seed0", "best", "cpu", bad2)

        # Architecture mismatch: scratchcnn state dict presented as resnet18.
        entry_arch = json.loads(json.dumps(entry))
        entry_arch["model"] = "resnet18"
        entry_arch["config_hash"] = protocol.CONFIG_HASHES["resnet18"]
        entry_arch["checkpoints"]["best"]["path"] = entry["checkpoints"]["best"]["path"]
        payload_path = tmp / entry["checkpoints"]["best"]["path"]
        payload = torch.load(payload_path, map_location="cpu", weights_only=True)
        payload["model"] = "resnet18"
        payload["config_hash"] = protocol.CONFIG_HASHES["resnet18"]
        torch.save(payload, payload_path)
        entry_arch["checkpoints"]["best"]["sha256"] = protocol.sha256_file(payload_path)
        entry_arch["checkpoints"]["best"]["size_bytes"] = payload_path.stat().st_size
        expect_raises("architecture mismatch rejected (missing resnet18 head)", model_loader.ModelVerificationError,
                      model_loader.load_e0_e1_model, tmp, "scratchcnn_seed0", "best", "cpu", entry_arch)

        # Wrong class count (5-class ScratchCNN checkpoint).
        tmp2 = Path(tempfile.mkdtemp(prefix="dssc_eval_ckpt5_"))
        try:
            entry5 = _make_synthetic_checkpoint(tmp2, num_classes=5)
            expect_raises("wrong class count rejected", model_loader.ModelVerificationError,
                          model_loader.load_e0_e1_model, tmp2, "scratchcnn_seed0", "best", "cpu", entry5)
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)

        # Metadata mismatches: seed and dataset_version.
        tmp3 = Path(tempfile.mkdtemp(prefix="dssc_eval_ckptmeta_"))
        try:
            entry_seed = _make_synthetic_checkpoint(tmp3, payload_overrides={"seed": 2})
            expect_raises("checkpoint seed metadata mismatch rejected", model_loader.ModelVerificationError,
                          model_loader.load_e0_e1_model, tmp3, "scratchcnn_seed0", "best", "cpu", entry_seed)
        finally:
            shutil.rmtree(tmp3, ignore_errors=True)
        tmp4 = Path(tempfile.mkdtemp(prefix="dssc_eval_ckptds_"))
        try:
            entry_ds = _make_synthetic_checkpoint(tmp4, payload_overrides={"dataset_version": "wrong"})
            expect_raises("checkpoint dataset_version mismatch rejected", model_loader.ModelVerificationError,
                          model_loader.load_e0_e1_model, tmp4, "scratchcnn_seed0", "best", "cpu", entry_ds)
        finally:
            shutil.rmtree(tmp4, ignore_errors=True)

        # Unknown run id is rejected.
        expect_raises("unknown run_id rejected", model_loader.ModelVerificationError,
                      model_loader.load_e0_e1_model, tmp, "resnet18_seed9", "best", "cpu")

        # last_checkpoint-like payload with NumPy objects: trusted fallback only after SHA verification.
        tmp_last = Path(tempfile.mkdtemp(prefix="dssc_eval_ckptlast_"))
        try:
            model_l = ScratchCNN(num_classes=10)
            payload_last = {
                "model": "scratchcnn", "seed": 0, "config_hash": protocol.CONFIG_HASHES["scratchcnn"],
                "dataset_version": protocol.DATASET_VERSION, "completed_epoch": 5, "total_epochs": 5,
                "history_rows": [{"epoch": 1, "val_macro_f1": np.float64(0.5)}],
                "rng_state": np.array([1, 2, 3], dtype=np.uint32),
                "model_state_dict": model_l.state_dict(),
            }
            rel_l = "experiments/runs/scratchcnn_seed0/last_checkpoint.pt"
            path_l = tmp_last / rel_l
            path_l.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload_last, path_l)
            entry_l = {
                "model": "scratchcnn", "seed": 0, "config_hash": protocol.CONFIG_HASHES["scratchcnn"],
                "checkpoints": {"last": {
                    "path": rel_l, "sha256": protocol.sha256_file(path_l),
                    "size_bytes": path_l.stat().st_size, "epoch_key": "completed_epoch", "epoch": 5,
                }},
            }
            loaded_l = model_loader.load_e0_e1_model(tmp_last, "scratchcnn_seed0", "last", "cpu", entry_l)
            check("last checkpoint with numpy payload loads via SHA-verified trusted fallback",
                  "weights_only=False" in loaded_l.load_mode and loaded_l.load_mode.startswith("weights_only=False"))
            expect_raises("numpy payload rejected for best checkpoint kind (no fallback)",
                          model_loader.ModelVerificationError,
                          model_loader.load_e0_e1_model, tmp_last, "scratchcnn_seed0", "best", "cpu",
                          {**entry_l, "checkpoints": {"best": entry_l["checkpoints"]["last"]}})
            bad_l = json.loads(json.dumps(entry_l))
            bad_l["checkpoints"]["last"]["sha256"] = "f" * 64
            expect_raises("last checkpoint SHA mismatch rejected before load", model_loader.ModelVerificationError,
                          model_loader.load_e0_e1_model, tmp_last, "scratchcnn_seed0", "last", "cpu", bad_l)
        finally:
            shutil.rmtree(tmp_last, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Inference, prediction schema and metrics tests
# ---------------------------------------------------------------------------

def _make_tiny_validation_request(tmp: Path, n: int = 4):
    image_dir = tmp / "data" / "raw" / "tiny"
    image_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    records = []
    for i in range(n):
        arr = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
        p = image_dir / f"img_{i}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        records.append({"image_id": f"img_{i}", "label": i % 10, "image_path": str(p), "relative_path": str(p)})
    request = guards.DatasetRequest(
        mode=guards.DatasetMode.VALIDATION_DRY_RUN, project_root=tmp.resolve(),
        dataset_root=(tmp / "data").resolve(), manifest_path=(tmp / "data" / "manifests" / "val.csv").resolve(),
        image_path_base=tmp.resolve(), image_id_column="candidate_id", path_column="view_path",
    )
    return records, request


def test_inference_and_schema() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="dssc_eval_infer_"))
    try:
        records, request = _make_tiny_validation_request(tmp, n=4)
        transform = inference.build_eval_transform_for_protocol()
        ds = inference.EvaluationImageDataset(records, transform, request)
        x, y, idx = ds[0]
        check("evaluation dataset returns transformed 3x224x224 tensor and label", tuple(x.shape) == (3, 224, 224) and y == 0 and idx == 0)
        expect_raises("unsupported preprocessing_id rejected", inference.EvaluationDataError,
                      inference.build_eval_transform_for_protocol, "imagenet_crop_v2")

        torch.manual_seed(0)
        model = ScratchCNN(num_classes=10).eval()
        r1 = inference.run_inference(model, ds, device="cpu", batch_size=2)
        r2 = inference.run_inference(model, ds, device="cpu", batch_size=2)
        check("inference deterministic: two passes identical",
              bool(np.array_equal(r1["logits"], r2["logits"])) and bool(np.array_equal(r1["labels"], r2["labels"])))
        check("inference logits shape (4, 10) finite", r1["logits"].shape == (4, 10) and bool(np.all(np.isfinite(r1["logits"]))))

        # NaN/Inf and shape rejection.
        expect_raises("NaN logits rejected", inference.EvaluationDataError,
                      inference.verify_logits_and_labels, np.full((2, 10), np.nan), np.array([0, 1]))
        expect_raises("Inf logits rejected", inference.EvaluationDataError,
                      inference.verify_logits_and_labels, np.full((2, 10), np.inf), np.array([0, 1]))
        expect_raises("wrong logits shape rejected", inference.EvaluationDataError,
                      inference.verify_logits_and_labels, np.zeros((2, 9)), np.array([0, 1]))
        expect_raises("label out of range rejected", inference.EvaluationDataError,
                      inference.verify_logits_and_labels, np.zeros((2, 10)), np.array([0, 10]))
        expect_raises("row-count mismatch rejected", inference.EvaluationDataError,
                      inference.verify_logits_and_labels, np.zeros((2, 10)), np.array([0, 1]), n_expected=4)

        loaded = model_loader.LoadedModel(
            model=model, run_id="scratchcnn_seed0", model_name="scratchcnn", seed=0,
            checkpoint_kind="best", checkpoint_path="synthetic", checkpoint_sha256="a" * 64,
            checkpoint_size_bytes=1, checkpoint_epoch=5, config_hash=protocol.CONFIG_HASHES["scratchcnn"],
            dataset_version=protocol.DATASET_VERSION, preprocessing_id=protocol.PREPROCESSING_ID,
            n_parameters=391466,
        )
        conf = inference.softmax(r1["logits"].astype(np.float64)).max(axis=1)
        tau = float(np.min(conf))  # accept all synthetic rows deterministically
        frame = inference.build_prediction_frame(r1, records, loaded, temperature=0.8, threshold_tau=tau)
        check("prediction frame has full schema", list(frame.columns) == list(inference.PREDICTION_COLUMNS))
        check("prediction frame rows and provenance", len(frame) == 4
              and set(frame["checkpoint_sha256"]) == {"a" * 64}
              and set(frame["model_id"]) == {"scratchcnn"}
              and set(frame["dataset_version"]) == {protocol.DATASET_VERSION})
        check("temperature scaling preserves predicted labels",
              bool(np.array_equal(frame["predicted_label"].to_numpy(),
                                  frame[[f"calibrated_prob_{c}" for c in range(10)]].to_numpy(float).argmax(axis=1))))
        info = inference.validate_prediction_frame(frame, n_expected=4, temperature=0.8, threshold_tau=tau)
        check("validate_prediction_frame passes on valid frame", info["n_rows"] == 4 and info["probability_sum_max_abs_dev"] < 1e-9)

        # Mutation tests.
        bad = frame.copy(); bad.loc[0, "prob_3"] = np.nan
        expect_raises("NaN probability rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, bad, n_expected=4, temperature=0.8, threshold_tau=tau)
        bad = frame.copy(); bad.loc[0, "prob_3"] = 5.0
        expect_raises("probability row-sum violation rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, bad, n_expected=4, temperature=0.8, threshold_tau=tau)
        bad = frame.copy(); bad.loc[0, "predicted_label"] = int((int(bad.loc[0, "predicted_label"]) + 1) % 10)
        expect_raises("predicted_label != argmax rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, bad, n_expected=4, temperature=0.8, threshold_tau=tau)
        bad = frame.copy(); bad.loc[0, "accepted"] = not bool(bad.loc[0, "accepted"])
        expect_raises("accepted flag inconsistency rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, bad, n_expected=4, temperature=0.8, threshold_tau=tau)
        bad = frame.copy(); bad["prob_3"] = bad["prob_3"].astype(object); bad.loc[0, "prob_3"] = "not-a-number"
        expect_raises("non-numeric probability rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, bad, n_expected=4, temperature=0.8, threshold_tau=tau)
        dropped = frame.drop(columns=["prob_3"])
        expect_raises("missing probability column rejected (shape validation)", inference.EvaluationDataError,
                      inference.validate_prediction_frame, dropped, n_expected=4, temperature=0.8, threshold_tau=tau)
        expect_raises("wrong row count rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, frame, n_expected=5, temperature=0.8, threshold_tau=tau)
        expect_raises("wrong temperature rejected", inference.EvaluationDataError,
                      inference.validate_prediction_frame, frame, n_expected=4, temperature=0.9, threshold_tau=tau)

        # Metrics: reuse frozen conventions and match selective_operating_point when tau is the same percentile.
        conf_vals = frame["confidence"].to_numpy(float)
        tau20 = float(np.percentile(conf_vals, 20, method="linear"))
        frame20 = inference.build_prediction_frame(r1, records, loaded, temperature=0.8, threshold_tau=tau20)
        m = metrics_module.compute_prediction_metrics(frame20, temperature=0.8, threshold_tau=tau20,
                                                      secondary_threshold_tau=tau20)
        op = calibration.selective_operating_point(conf_vals, frame20["predicted_label"].to_numpy(int),
                                                   frame20["true_label"].to_numpy(int), 0.80)
        sp = m["selective"]["primary"]
        keys = ["confidence_threshold", "n_accepted", "n_ties_at_threshold", "actual_coverage",
                "selective_accuracy", "selective_risk", "selective_gain", "selective_macro_f1"]
        check("selective_at_fixed_threshold matches Stage 7 operating point on synthetic data",
              all(abs(float(sp[k]) - float(op[k])) < 1e-12 for k in keys))
        check("metrics: accuracy/Macro-F1 invariant under temperature scaling",
              m["baseline"]["accuracy"] == m["calibrated"]["accuracy"] and m["baseline"]["macro_f1"] == m["calibrated"]["macro_f1"])
        check("metrics: confusion matrix sums to n", int(np.sum(m["confusion_matrix"]["raw"])) == 4)
        check("metrics: secondary selective block computed", m["selective"]["secondary"] is not None
              and "actual_coverage" in m["selective"]["secondary"])
        check("metrics: reliability bins are 15 bins", m["reliability"]["bins"] == 15)

        # Fixed-threshold edge case: empty accepted set -> NaN selective metrics, coverage 0.
        empty = metrics_module.selective_at_fixed_threshold(np.array([0.2, 0.3]), np.array([0, 1]), np.array([0, 1]), 0.9)
        check("empty accepted set: coverage 0 and NaN selective accuracy",
              empty["n_accepted"] == 0 and empty["actual_coverage"] == 0.0 and np.isnan(empty["selective_accuracy"]))

        # Save refuses overwrite.
        save_dir = tmp / "saved"; save_dir.mkdir()
        p = inference.save_prediction_frame(frame, save_dir / "x.csv")
        check("prediction frame saved", p.is_file() and len(pd.read_csv(p)) == 4)
        expect_raises("prediction file overwrite refused", inference.EvaluationDataError,
                      inference.save_prediction_frame, frame, p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Bootstrap tests
# ---------------------------------------------------------------------------

def test_bootstrap() -> None:
    rng = np.random.default_rng(7)
    y_true = np.tile(np.arange(10), 20)
    y_pred = rng.integers(0, 10, size=len(y_true))
    sk = float(f1_score(y_true, y_pred, labels=list(range(10)), average="macro", zero_division=0))
    check("fast macro-F1 matches sklearn", abs(bootstrap.macro_f1(y_true, y_pred) - sk) < 1e-12)
    sk_p, sk_r, sk_f, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(10)), zero_division=0)
    check("fast per-class F1 matches sklearn", bool(np.allclose(bootstrap.per_class_f1(y_true, y_pred), sk_f, atol=1e-12)))
    check("accuracy matches numpy", bootstrap.accuracy(y_true, y_pred) == float(np.mean(y_true == y_pred)))
    # Absent class in a tiny resample: F1 = 0 by convention.
    check("absent class F1 = 0 by convention",
          bootstrap.macro_f1(np.array([0, 0]), np.array([0, 0])) == pytest_like_expected(1 / 10))

    wrong = (y_true + 1) % 10
    perfect = y_true.copy()
    model_runs = {m: [f"{m}_seed{s}" for s in protocol.SEEDS] for m in protocol.MODEL_ORDER}
    val_runs = {f"{m}_seed{s}": (y_true, perfect) for m in protocol.MODEL_ORDER for s in protocol.SEEDS}

    # H1: val perfect, phone all wrong -> D = 1 for both models, CI [1, 1], fully supported.
    phone_wrong_runs = {k: (y_true, wrong) for k in val_runs}
    h1 = bootstrap.independent_bootstrap_domain_drop(val_runs, phone_wrong_runs, model_runs, n_boot=200, seed=2026)
    m0 = h1["models"]["scratchcnn"]
    check("H1 synthetic: domain drop = 1.0 for both models",
          abs(m0["domain_drop"] - 1.0) < 1e-12 and abs(h1["models"]["resnet18"]["domain_drop"] - 1.0) < 1e-12)
    check("H1 synthetic: CI = [1, 1] and fully supported",
          abs(m0["ci_low"] - 1.0) < 1e-12 and abs(m0["ci_high"] - 1.0) < 1e-12
          and h1["h1_overall"] == "fully supported")
    check("H1 synthetic: 3 per-seed entries with mean/sd summary",
          len(m0["per_seed"]) == 3 and abs(m0["seed_summary"]["mean"] - 1.0) < 1e-12)
    # H1 partial: E0 phone wrong (supported), E1 phone perfect (D=0 -> inconclusive).
    phone_mixed = {**{f"scratchcnn_seed{s}": (y_true, wrong) for s in protocol.SEEDS},
                   **{f"resnet18_seed{s}": (y_true, perfect) for s in protocol.SEEDS}}
    h1_part = bootstrap.independent_bootstrap_domain_drop(val_runs, phone_mixed, model_runs, n_boot=200, seed=2026)
    check("H1 synthetic: partially supported when exactly one model supported",
          h1_part["h1_overall"] == "partially supported"
          and h1_part["models"]["resnet18"]["classification"] == "inconclusive")
    # H1 opposite direction: validation wrong, phone perfect -> D = -1, contrary evidence.
    val_wrong_runs = {k: (y_true, wrong) for k in val_runs}
    phone_perfect_runs = {k: (y_true, perfect) for k in val_runs}
    h1_contrary = bootstrap.independent_bootstrap_domain_drop(val_wrong_runs, phone_perfect_runs, model_runs, n_boot=100, seed=2026)
    check("H1 synthetic: contrary evidence when D < 0 and CI upper < 0",
          h1_contrary["models"]["scratchcnn"]["classification"] == "contrary evidence"
          and h1_contrary["h1_overall"] == "not supported")
    # Independent bootstrap index matrices are different objects with expected shapes.
    iv, ip = bootstrap.independent_index_matrices(229, 200, n_boot=50, seed=2026)
    check("independent index matrices shapes (50,229)/(50,200)",
          iv.shape == (50, 229) and ip.shape == (50, 200))
    check("independent matrices deterministic", bool(np.array_equal(iv, bootstrap.independent_index_matrices(229, 200, 50, 2026)[0])))

    # H2: model_a perfect, model_b all wrong -> delta = 1, CI [1, 1], supported.
    phone_a = {f"resnet18_seed{s}": (y_true, perfect) for s in protocol.SEEDS}
    phone_b = {f"scratchcnn_seed{s}": (y_true, wrong) for s in protocol.SEEDS}
    h2 = bootstrap.paired_bootstrap_model_comparison({**phone_a, **phone_b}, model_runs, n_boot=200, seed=2026)
    check("H2 synthetic: delta = 1, CI = [1,1], supported",
          abs(h2["delta"] - 1.0) < 1e-12 and abs(h2["ci_low"] - 1.0) < 1e-12
          and abs(h2["ci_high"] - 1.0) < 1e-12 and h2["classification"] == "supported")
    check("H2 synthetic: seed heterogeneity all positive", h2["seed_heterogeneity"]["sign_agreement_all_positive"] is True
          and h2["seed_heterogeneity"]["n_seeds_positive"] == 3)
    check("H2 synthetic: secondary accuracy difference and per-class block present",
          abs(h2["accuracy_difference_secondary"]["delta"] - 1.0) < 1e-12
          and len(h2["per_class_f1_difference_secondary"]["classes"]) == 10)
    # H2 identical models -> delta 0, inconclusive, CI [0,0].
    h2_same = bootstrap.paired_bootstrap_model_comparison(
        {**phone_a, **{f"scratchcnn_seed{s}": (y_true, perfect) for s in protocol.SEEDS}},
        model_runs, n_boot=100, seed=2026)
    check("H2 synthetic: identical models -> inconclusive",
          h2_same["classification"] == "inconclusive" and abs(h2_same["delta"]) < 1e-12)

    # H3b: sharpening T<1 improves NLL for confident correct predictions; softening T>1 worsens it.
    logits = np.zeros((40, 10))
    logits[:, 0] = 4.0
    logits[:, 1] = 1.0
    logits += 0.01 * rng.normal(size=logits.shape)
    y = np.zeros(40, dtype=int)
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    h3_improved = bootstrap.paired_bootstrap_calibration_transfer(logits, probs, y, 0.5, n_boot=100, seed=2026)
    h3_worsened = bootstrap.paired_bootstrap_calibration_transfer(logits, probs, y, 2.0, n_boot=100, seed=2026)
    check("H3b synthetic: sharpening T<1 -> NLL improved", h3_improved["nll"]["classification"] == "improved"
          and h3_improved["nll"]["ci_high"] < 0)
    check("H3b synthetic: softening T>1 -> NLL worsened", h3_worsened["nll"]["classification"] == "worsened"
          and h3_worsened["nll"]["ci_low"] > 0)
    check("H3b synthetic: accuracy unchanged by construction", h3_improved["accuracy"]["delta_point"] == 0.0
          and h3_improved["accuracy"]["unchanged_by_construction"] is True)

    # H4: high-confidence correct / low-confidence wrong -> selective gain > 0, supported.
    n = 40
    y_true = np.tile(np.arange(10), 4)
    y_pred_ok = y_true.copy()
    y_pred_ok[-8:] = (y_true[-8:] + 1) % 10  # 8 wrong low-confidence predictions
    conf = np.full(n, 0.9)
    conf[-8:] = 0.2
    confs = {rid: conf for rid in [f"{m}_seed{s}" for m in protocol.MODEL_ORDER for s in protocol.SEEDS]}
    yts = {rid: y_true for rid in confs}
    yps = {rid: y_pred_ok for rid in confs}
    taus = {rid: 0.5 for rid in confs}
    h4 = bootstrap.paired_bootstrap_selective_gain(confs, yts, yps, taus, model_runs, n_boot=200, seed=2026)
    res = h4["models"]["resnet18"]
    check("H4 synthetic: selective gain = 0.2 and supported", abs(res["delta_sa"] - 0.2) < 1e-12
          and res["classification"] == "supported" and res["ci_low"] > 0)
    check("H4 synthetic: coverage = 0.8 (32/40 accepted) and reported",
          abs(res["coverage_mean"] - 0.8) < 1e-12 and len(res["per_seed"]) == 3)
    check("H4 synthetic: zero B0 when all accepted", all(x["B0"] == 0 for x in res["per_seed"]))
    # H4 boundary + degeneracy: only one accepted sample out of four -> many bootstrap resamples empty.
    conf_deg = np.array([0.9, 0.1, 0.1, 0.1])
    y4 = np.array([0, 1, 2, 3]); yp4 = y4.copy()
    confs_deg = {rid: conf_deg for rid in confs}
    yts_deg = {rid: y4 for rid in confs}
    yps_deg = {rid: yp4 for rid in confs}
    taus_deg = {rid: 0.5 for rid in confs}
    h4_deg = bootstrap.paired_bootstrap_selective_gain(confs_deg, yts_deg, yps_deg, taus_deg, model_runs, n_boot=500, seed=2026)
    d = h4_deg["models"]["resnet18"]
    check("H4 synthetic: boundary convention applied when accepted set empty (SA=0)",
          d["per_seed"][0]["B0"] > 0 and d["per_seed"][0]["B0_fraction"] > 0.01)
    check("H4 synthetic: degeneracy rule triggers not estimable", d["degeneracy"]["triggered"] is True
          and "not estimable" in d["classification"])
    check("H4 synthetic: coverage reported even when degenerate", d["coverage_mean"] == 0.25)
    # Observed coverage 0 case.
    h4_zero = bootstrap.paired_bootstrap_selective_gain(confs, yts, yps, {rid: 1.0 for rid in confs}, model_runs, n_boot=50, seed=2026)
    check("H4 synthetic: observed coverage 0 -> degenerate", h4_zero["models"]["resnet18"]["degeneracy"]["observed_coverage_zero"] is True
          and "not estimable" in h4_zero["models"]["resnet18"]["classification"])

    # Cluster bootstrap tests.
    cluster_ids = np.repeat(np.arange(5), 4)
    expanded, info = bootstrap.cluster_expanded_index_matrix(cluster_ids, n_boot=50, seed=2026)
    whole_clusters = all(all(len(set(block)) == 1 for block in (expanded[b].reshape(5, 4) // 4)) for b in range(50))
    check("cluster bootstrap: equal-size clusters expanded whole", expanded.shape == (50, 20) and whole_clusters
          and info == {"n_clusters": 5, "cluster_size": 4, "n_photos": 20})
    expect_raises("cluster bootstrap with unequal cluster sizes rejected", ValueError,
                  bootstrap.cluster_expanded_index_matrix, np.array([0, 0, 1]), 10, 2026)
    idx_c, info_c = bootstrap.cluster_expanded_index_matrix(np.tile(np.arange(50), 4), n_boot=10, seed=2026)
    check("cluster bootstrap phone design shape (10, 200)", idx_c.shape == (10, 200)
          and info_c == {"n_clusters": 50, "cluster_size": 4, "n_photos": 200})
    # Phone-like synthetic design: 10 classes x 5 specimens x 4 photos; photos of one specimen share a class.
    specimen_ids = np.repeat(np.arange(50), 4)          # 5 specimens per class, 4 photos each
    class_of_specimen = specimen_ids // 5               # 10 classes (synthetic)
    photo_class = class_of_specimen                    # class label for each photo
    cls_expanded, _ = bootstrap.cluster_expanded_index_matrix(specimen_ids, n_boot=20, seed=2026)
    whole = all(all(len(set(block)) == 1 for block in (cls_expanded[b].reshape(50, 4) // 4)) for b in range(20))
    classes_preserved = all(
        all(len(set(photo_class[cls_expanded[b][cls_expanded[b] // 4 == c] // 4])) == 1
            for c in set(cls_expanded[b] // 4))
        for b in range(20)
    )
    check("cluster bootstrap keeps specimen clusters whole and never mixes classes",
          whole and classes_preserved)
    check("cluster bootstrap deterministic (repeat identical)",
          bool(np.array_equal(cls_expanded, bootstrap.cluster_expanded_index_matrix(specimen_ids, 20, 2026)[0])))
    # Output of smoke check embedded in dry-run.
    sm = run_evaluation.bootstrap_smoke_check()
    check("dry-run bootstrap smoke check PASS", sm["status"] == "PASS" and sm["n_failed"] == 0,
          f"{sm['n_checks']} checks")


def pytest_like_expected(value: float) -> float:
    return float(value)


# ---------------------------------------------------------------------------
# Protocol tests
# ---------------------------------------------------------------------------

def test_protocol_constants() -> None:
    from src import train

    check("protocol config hashes match src.train.compute_config_hash",
          train.compute_config_hash("scratchcnn") == protocol.CONFIG_HASHES["scratchcnn"]
          and train.compute_config_hash("resnet18") == protocol.CONFIG_HASHES["resnet18"])
    check("protocol run ids cover 6 runs", len(protocol.RUN_IDS) == 6)
    check("protocol frozen runs best checkpoint hashes are 64-hex strings",
          all(len(protocol.FROZEN_RUNS[r]["checkpoints"][k]["sha256"]) == 64
              for r in protocol.RUN_IDS for k in ("best", "last")))
    check("protocol seed policy approved: seed_averaged_metrics",
          protocol.SEED_POLICY_STATUS == "approved" and protocol.SEED_POLICY == "seed_averaged_metrics")
    check("protocol secondary analyses approved; E2 phone not approved; phone access authorized in Stage 13B",
          protocol.LAST_EPOCH_SENSITIVITY_STATUS == "approved"
          and protocol.SPECIMEN_CLUSTER_SENSITIVITY_STATUS == "approved"
          and protocol.E2_PHONE_EVALUATION_STATUS == "not_approved"
          and protocol.PHONE_TEST_ACCESS_STATUS == "authorized_stage13b_2026-12-21")
    check("protocol last-vs-best weight identity map has 4 identical + 2 differing runs",
          sum(protocol.LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS.values()) == 4
          and protocol.LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS["resnet18_seed1"] is False
          and protocol.LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS["resnet18_seed2"] is False)
    check("protocol class names canonical",
          protocol.CLASS_NAMES == ["apple", "banana", "bell_pepper", "carrot", "cucumber",
                                   "lemon", "onion", "orange", "potato", "tomato"])
    check("protocol bootstrap constants B=10000 seed=2026",
          protocol.N_BOOTSTRAP == 10000 and protocol.BOOTSTRAP_SEED == 2026)
    check("CLIP frozen reference prompt hash matches its prompt list",
          __import__("hashlib").sha256("\n".join(protocol.CLIP_FROZEN["prompts"]).encode()).hexdigest()
          == protocol.CLIP_FROZEN["prompt_list_sha256"])


def test_phone_assembly() -> None:
    """Synthetic end-to-end check of the H1–H4 assembly function (no phone data)."""
    tmp = Path(tempfile.mkdtemp(prefix="dssc_eval_assembly_"))
    try:
        rng = np.random.default_rng(3)
        n_phone = 40
        y_true = np.tile(np.arange(10), 4)
        for rid in protocol.RUN_IDS:
            d = tmp / "experiments" / "runs" / rid
            d.mkdir(parents=True, exist_ok=True)
            yv = np.tile(np.arange(10), 23)[:229]
            yp = yv.copy()
            yp[:20] = (yp[:20] + 1) % 10
            pd.DataFrame({"y_true": yv, "y_pred": yp}).to_csv(d / "val_predictions.csv", index=False)
        frames, params = {}, {}
        for rid in protocol.RUN_IDS:
            logits = rng.normal(size=(n_phone, 10)) * 0.5
            for i in range(n_phone):
                cls = int(y_true[i]) if i < 32 else int((y_true[i] + 1) % 10)
                logits[i, cls] += 2.0
            probs = calibration.softmax(logits)
            pred = probs.argmax(axis=1)
            cal_probs = calibration.softmax(logits / 0.8)
            frames[rid] = pd.DataFrame({
                "image_id": [f"p_{i}" for i in range(n_phone)],
                "true_label": y_true,
                "predicted_label": pred,
                "confidence": probs.max(axis=1),
                **{f"logits_{c}": logits[:, c] for c in range(10)},
                **{f"prob_{c}": probs[:, c] for c in range(10)},
                "calibrated_confidence": cal_probs.max(axis=1),
            })
            params[rid] = {"temperature": 0.8, "threshold_tau": 0.5,
                           "secondary_temperature_scaled_tau": 0.5}
        specimen_labels = np.repeat(np.arange(10), 4)  # synthetic 10 clusters x 4 photos
        res = run_evaluation.evaluate_phone_predictions(
            tmp, frames, params, specimen_labels=specimen_labels, n_boot=50, seed=2026
        )
        hyp = res["hypotheses"]
        check("phone assembly returns H1/H2/H3b/H4 + cluster sensitivity",
              set(hyp) == {"H1", "H2", "H3b", "H4"} and "sensitivity_specimen_cluster" in res)
        check("phone assembly H1 records both models", set(hyp["H1"]["models"]) == {"scratchcnn", "resnet18"})
        check("phone assembly H2 delta is numeric", isinstance(hyp["H2"]["delta"], float))
        check("phone assembly H3b has six per-run results and by-model summary",
              len(hyp["H3b"]["per_run"]) == 6 and "by_model" in hyp["H3b"])
        check("phone assembly H4 primary and secondary present",
              "primary" in hyp["H4"] and "secondary" in hyp["H4"])
        check("phone assembly sensitivity block has H1/H2/H4",
              {"H1", "H2", "H4_primary"} <= set(res["sensitivity_specimen_cluster"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_last_epoch_sensitivity() -> None:
    """Synthetic test of the approved last-epoch sensitivity assembly (no phone data)."""
    y_true = np.tile(np.arange(10), 20)
    wrong = (y_true + 1) % 10
    perfect = y_true.copy()
    model_runs = {m: [f"{m}_seed{s}" for s in protocol.SEEDS] for m in protocol.MODEL_ORDER}
    val_last = {rid: (y_true, perfect) for rid in protocol.RUN_IDS}
    phone_last = {rid: (y_true, wrong) for rid in protocol.RUN_IDS}
    sens = run_evaluation.last_epoch_sensitivity_analysis(val_last, phone_last, model_runs, n_boot=200, seed=2026)
    check("last-epoch sensitivity: secondary label and H1 structure",
          sens["name"] == "H1_selection_optimism_sensitivity_last_epoch"
          and sens["status"] == "secondary_sensitivity" and "h1_overall" in sens)
    check("last-epoch sensitivity synthetic: drop = 1 with CI [1,1] for both models",
          abs(sens["models"]["scratchcnn"]["domain_drop"] - 1.0) < 1e-12
          and abs(sens["models"]["resnet18"]["domain_drop"] - 1.0) < 1e-12
          and sens["h1_overall"] == "fully supported")
    check("last-epoch sensitivity deterministic (repeat identical)",
          run_evaluation.last_epoch_sensitivity_analysis(val_last, phone_last, model_runs, n_boot=200, seed=2026)["models"]["resnet18"]["ci_low"]
          == sens["models"]["resnet18"]["ci_low"])


def main() -> int:
    t0 = time.time()
    test_guards()
    test_model_loader()
    test_inference_and_schema()
    test_bootstrap()
    test_phone_assembly()
    test_last_epoch_sensitivity()
    test_protocol_constants()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed in {time.time() - t0:.1f}s")
    if n_fail:
        print("FAILED CHECKS:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(" -", name, detail)
        return 1
    print("ALL EVALUATION PIPELINE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
