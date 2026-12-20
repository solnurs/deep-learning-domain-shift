"""Technical checks for the Stage 4B training pipeline.

Run from the repository root:  python3 tests/test_training_pipeline.py

These checks use dummy tensors and a tiny synthetic temporary dataset only.
No real training is run and the phone test set is never touched.
"""
from __future__ import annotations

import copy
import hashlib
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
from sklearn.metrics import f1_score
from torchvision.models import ResNet18_Weights, resnet18

from src import config as config_module
from src import data as data_module
from src import models, train

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(condition), detail))
    print(("PASS " if condition else "FAIL ") + name + (f" | {detail}" if detail else ""))


def make_tiny_project(tmp: Path) -> Path:
    """Create a tiny synthetic project (8 train / 4 val PNG images, classes 0,1)."""
    rng = np.random.default_rng(0)
    image_dir = tmp / "data" / "raw" / "tiny"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir = tmp / "data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rows_train, rows_val = [], []
    for split, n_per_class, rows in [("train", 4, rows_train), ("val", 2, rows_val)]:
        for class_id in (0, 1):
            for k in range(n_per_class):
                cid = f"tiny_{split}_{class_id}_{k}"
                arr = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(arr, mode="RGB").save(image_dir / f"{cid}.png")
                rows.append({
                    "candidate_id": cid,
                    "class_id": class_id,
                    "class_name": config_module.CLASSES[class_id],
                    "source": "synthetic",
                    "group_id": f"S_{cid}",
                    "image_path": f"data/raw/tiny/{cid}.png",
                })
    pd.DataFrame(rows_train).to_csv(manifests_dir / "train.csv", index=False)
    pd.DataFrame(rows_val).to_csv(manifests_dir / "val.csv", index=False)
    return tmp


def test_architectures() -> None:
    print("\n== 1. Architectures ==")
    e0 = models.build_model("scratchcnn")
    check("E0 trainable parameters == 391,466", models.count_trainable_parameters(e0) == 391466,
          str(models.count_trainable_parameters(e0)))
    check("E0 all parameters trainable", all(p.requires_grad for p in e0.parameters()))
    convs = [m for m in e0.modules() if isinstance(m, torch.nn.Conv2d)]
    bns = [m for m in e0.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    pools = [m for m in e0.modules() if isinstance(m, torch.nn.MaxPool2d)]
    drops = [m for m in e0.modules() if isinstance(m, torch.nn.Dropout)]
    linears = [m for m in e0.modules() if isinstance(m, torch.nn.Linear)]
    check("E0 4 Conv3x3 pad1 bias=False, channels 32/64/128/256",
          len(convs) == 4 and [c.out_channels for c in convs] == [32, 64, 128, 256]
          and all(c.kernel_size == (3, 3) and c.padding == (1, 1) and c.bias is None for c in convs))
    check("E0 4 BatchNorm2d + 4 MaxPool2d + 1 Dropout(0.3) + Linear(256->10)",
          len(bns) == 4 and len(pools) == 4 and len(drops) == 1 and drops[0].p == 0.3
          and len(linears) == 1 and linears[0].in_features == 256 and linears[0].out_features == 10)

    e1 = models.build_model("resnet18")
    check("E1 trainable parameters == 11,181,642", models.count_trainable_parameters(e1) == 11181642,
          str(models.count_trainable_parameters(e1)))
    check("E1 has no frozen parameters",
          sum(1 for p in e1.parameters() if not p.requires_grad) == 0)
    check("E1 final fc is Linear(512 -> 10)",
          isinstance(e1.fc, torch.nn.Linear) and e1.fc.in_features == 512 and e1.fc.out_features == 10)
    ref = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    check("E1 backbone weights equal ImageNet1K_V1 pretrained conv1",
          torch.equal(e1.conv1.weight.detach(), ref.conv1.weight.detach()))
    bn_mods = [m for m in e1.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    e1.train()
    check("E1 BatchNorm layers are trainable/training mode (running stats update)",
          len(bn_mods) > 0 and all(m.training for m in bn_mods) and all(m.weight.requires_grad for m in bn_mods))

    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([0, 1], dtype=torch.long)
    for name, model in [("E0", e0), ("E1", e1)]:
        logits = model(x)
        check(f"{name} dummy forward shape (2, 10) float32",
              tuple(logits.shape) == (2, 10) and logits.dtype == torch.float32)
        loss = torch.nn.CrossEntropyLoss()(logits, y)
        model.zero_grad(set_to_none=True)
        loss.backward()
        grads_ok = all(p.grad is not None for p in model.parameters() if p.requires_grad)
        check(f"{name} dummy backward produces gradients for all trainable params", grads_ok,
              f"loss={float(loss.detach()):.4f}")
    del e0, e1, ref, x, y


def test_config() -> None:
    print("\n== 2. Training configuration ==")
    expected = {
        "scratchcnn": {"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 32, "epochs": 5,
                       "t_max": 5, "eta_min": 1e-6, "betas": [0.9, 0.999], "eps": 1e-8},
        "resnet18": {"learning_rate": 1e-4, "weight_decay": 1e-4, "batch_size": 32, "epochs": 5,
                     "t_max": 5, "eta_min": 1e-6, "betas": [0.9, 0.999], "eps": 1e-8},
    }
    for model_name, values in expected.items():
        cfg = train.TRAINING_CONFIGS[model_name]
        ok = all(cfg[k] == v for k, v in values.items())
        ok = ok and cfg["optimizer"] == "AdamW" and cfg["loss"] == "CrossEntropyLoss"
        ok = ok and cfg["shuffle"] is True and cfg["drop_last"] is False
        ok = ok and cfg["scheduler"] == "CosineAnnealingLR" and cfg["precision"] == "fp32"
        ok = ok and cfg["amp"] is False and cfg["early_stopping"] is None and cfg["seeds"] == [0, 1, 2]
        check(f"{model_name}: approved hyperparameters exact", ok)
    c0 = train.get_run_config("scratchcnn", 0)
    c1 = train.get_run_config("scratchcnn", 1)
    check("get_run_config differs only by seed/run_id across seeds",
          {k: v for k, v in c0.items() if k not in ("seed", "run_id")}
          == {k: v for k, v in c1.items() if k not in ("seed", "run_id")}
          and c0["config_hash"] == c1["config_hash"] and train.compute_config_hash("scratchcnn") == c0["config_hash"])
    check("config hash differs between architectures",
          train.compute_config_hash("scratchcnn") != train.compute_config_hash("resnet18"))
    try:
        train.get_run_config("scratchcnn", 7)
        invalid_ok = False
    except ValueError:
        invalid_ok = True
    check("invalid seed rejected", invalid_ok)


def test_metrics_and_helpers() -> None:
    print("\n== 3. Metrics and checkpoint helpers ==")
    logits = torch.tensor([
        [2.0, 0.1, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.1, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ])
    labels = torch.tensor([0, 1, 2])
    m = train.compute_classification_metrics(logits, labels)
    logits64 = logits.double()
    expected_nll = torch.nn.functional.cross_entropy(logits64, labels, reduction="mean").item()
    preds = logits.argmax(dim=1).numpy()
    expected_f1 = f1_score(labels.numpy(), preds, labels=list(range(10)), average="macro", zero_division=0)
    check("macro-F1 uses fixed labels 0..9 with zero_division=0",
          abs(m["macro_f1"] - expected_f1) < 1e-12, f"macro_f1={m['macro_f1']:.4f}")
    check("NLL and accuracy computed correctly",
          abs(m["loss"] - expected_nll) < 1e-12 and abs(m["accuracy"] - 1.0) < 1e-12)

    # A class absent from predictions still stays in the macro average (F1 = 0)
    all_same = torch.tensor([[5.0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] * 2)
    m2 = train.compute_classification_metrics(all_same, torch.tensor([0, 1]))
    exp2 = f1_score([0, 1], [0, 0], labels=list(range(10)), average="macro", zero_division=0)
    check("absent class in predictions handled as F1=0", abs(m2["macro_f1"] - exp2) < 1e-12,
          f"macro_f1={m2['macro_f1']:.4f}")

    check("checkpoint tie-break: higher macro-F1 wins", train.is_better_checkpoint(0.6, 0.5, 0.5, 0.1))
    check("checkpoint tie-break: equal macro-F1, lower NLL wins",
          train.is_better_checkpoint(0.5, 0.2, 0.5, 0.3))
    check("checkpoint tie-break: equal macro-F1 and NLL keeps earlier epoch",
          not train.is_better_checkpoint(0.5, 0.3, 0.5, 0.3))
    check("checkpoint tie-break: worse macro-F1 loses", not train.is_better_checkpoint(0.4, 0.01, 0.5, 0.3))
    rows = [
        {"epoch": 1, "val_macro_f1": 0.5, "val_loss": 0.4, "epochs_since_best": 0},
        {"epoch": 2, "val_macro_f1": 0.5, "val_loss": 0.3, "epochs_since_best": 1},
        {"epoch": 3, "val_macro_f1": 0.5, "val_loss": 0.3, "epochs_since_best": 2},
        {"epoch": 4, "val_macro_f1": 0.5, "val_loss": 0.35, "epochs_since_best": 3},
    ]
    best_row = train.select_best_row_from_history(rows)
    check("history best-row selection applies tie-break (lower NLL, then earlier epoch)",
          best_row["epoch"] == 2)
    check("first_sustained_degradation_epoch = first epoch with epochs_since_best >= 3",
          train.compute_first_sustained_degradation_epoch(rows) == 4
          and train.compute_first_sustained_degradation_epoch(rows[:3]) is None)


def test_manifests_and_dataset() -> None:
    print("\n== 4. Frozen manifests and dataset ==")
    train_path = ROOT / "data" / "manifests" / "train.csv"
    val_path = ROOT / "data" / "manifests" / "val.csv"
    tr = train.load_split_manifest(train_path)
    va = train.load_split_manifest(val_path)
    tr_info = train.validate_split_manifest(tr, ROOT, name="train", require_files=True, expected_rows=917)
    va_info = train.validate_split_manifest(va, ROOT, name="validation", require_files=True, expected_rows=229)
    check("frozen train manifest: 917 rows, class mapping valid, files exist",
          tr_info["rows"] == 917 and sum(tr_info["class_counts"].values()) == 917)
    check("frozen validation manifest: 229 rows, class mapping valid, files exist",
          va_info["rows"] == 229 and sum(va_info["class_counts"].values()) == 229)
    check("all 10 fixed classes present in train and validation",
          all(v > 0 for v in tr_info["class_counts"].values())
          and all(v > 0 for v in va_info["class_counts"].values()))
    check("no phone test paths in frozen manifests",
          not any("test_phone" in Path(p).parts for p in list(tr["image_path"]) + list(va["image_path"])))
    check("dataset_version deterministic",
          train.compute_dataset_version(train_path, val_path)
          == train.compute_dataset_version(train_path, val_path))

    bad = va.copy()
    bad.loc[0, "image_path"] = "data/test_phone/apple/apple_s1_daylight.jpg"
    rejected = False
    try:
        train.validate_split_manifest(bad, ROOT, name="bad", require_files=False)
    except ValueError:
        rejected = True
    check("manifest validator rejects phone-test paths", rejected)

    small_df = tr[tr["source"] == "openimages"].iloc[:1].copy()
    dataset = train.ManifestImageDataset(small_df, ROOT, data_module.build_eval_transform())
    image, label, idx = dataset[0]
    check("ManifestImageDataset returns eval-transformed tensor (3,224,224) and label",
          tuple(image.shape) == (3, 224, 224) and label == int(small_df["class_id"].iloc[0]) and idx == 0)


def test_reproducibility_and_output_check() -> None:
    print("\n== 5. Reproducibility utilities and output directory check ==")
    train.set_global_seed(123)
    a = (torch.rand(3).tolist(), np.random.rand(3).tolist())
    train.set_global_seed(123)
    b = (torch.rand(3).tolist(), np.random.rand(3).tolist())
    check("set_global_seed reproduces Python/NumPy/PyTorch streams", a == b)
    check("cuDNN deterministic flags set",
          torch.backends.cudnn.deterministic is True and torch.backends.cudnn.benchmark is False)

    state = train.capture_rng_state()
    train.set_global_seed(5)
    torch.rand(2)
    train.restore_rng_state(state)
    c1 = torch.rand(4).tolist()
    train.restore_rng_state(state)
    c2 = torch.rand(4).tolist()
    check("capture/restore RNG state reproduces torch draws", c1 == c2)

    g = torch.Generator().manual_seed(7)
    _ = torch.randint(0, 1000, (3,), generator=g)
    gs = g.get_state()
    next1 = torch.randint(0, 1000, (5,), generator=g).tolist()
    g.set_state(gs)
    next2 = torch.randint(0, 1000, (5,), generator=g).tolist()
    check("DataLoader generator state save/restore reproduces draws", next1 == next2)

    with tempfile.TemporaryDirectory() as tmp:
        info = train.check_output_root(Path(tmp) / "out", min_free_gb=0.001)
        check("check_output_root: writable directory accepted",
              info["ok"] and info["writable"] and info["free_gb"] is not None, info["message"])
        file_path = Path(tmp) / "not_a_dir"
        file_path.write_text("x")
        info2 = train.check_output_root(file_path)
        check("check_output_root: non-directory rejected", not info2["ok"])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_resume_checkpointing_and_outputs() -> None:
    print("\n== 6. Checkpoint / resume / outputs (tiny synthetic 2-epoch test) ==")
    original_cfg = copy.deepcopy(train.TRAINING_CONFIGS["scratchcnn"])
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = make_tiny_project(Path(tmp_str))
        try:
            # Test-only short schedule (in-process copy only; approved config is restored below)
            train.TRAINING_CONFIGS["scratchcnn"]["epochs"] = 2
            train.TRAINING_CONFIGS["scratchcnn"]["t_max"] = 2
            common = dict(model_name="scratchcnn", seed=0, project_root=tmp, data_root=tmp / "data",
                          num_workers=0, device="cpu", expected_train_rows=None, expected_val_rows=None,
                          verbose=False)

            # (a) uninterrupted 2-epoch run
            exp_a = tmp / "exp_a"
            res_a = train.run_training(experiments_dir=exp_a, **common)
            check("uninterrupted run completes 2 epochs", res_a["status"] == "completed"
                  and res_a["best_epoch"] in (1, 2))

            # (b) interrupted after epoch 1, then resumed
            exp_b = tmp / "exp_b"
            res_b1 = train.run_training(experiments_dir=exp_b, _stop_after_epoch=1, **common)
            run_dir_b = exp_b / "runs" / "scratchcnn_seed0"
            hist_b1 = pd.read_csv(run_dir_b / "history.csv")
            status_b1 = train.read_json(run_dir_b / "run_status.json")
            check("interruption after epoch 1: status interrupted, 1 history row, checkpoint exists",
                  res_b1["status"] == "interrupted" and len(hist_b1) == 1
                  and (run_dir_b / "last_checkpoint.pt").exists() and status_b1["status"] == "interrupted")
            res_b2 = train.run_training(experiments_dir=exp_b, **common)
            hist_b = pd.read_csv(run_dir_b / "history.csv")
            status_b = train.read_json(run_dir_b / "run_status.json")
            check("resume completes without repeating/duplicating epochs",
                  res_b2["status"] == "completed" and hist_b["epoch"].astype(int).tolist() == [1, 2]
                  and status_b["completed_epochs"] == 2 and status_b["resume_count"] == 1)

            # Compare untouched metrics and weights between uninterrupted and resumed runs
            timing_cols = {"epoch_time_sec", "train_time_sec", "train_eval_time_sec",
                           "val_eval_time_sec", "train_throughput_img_s", "peak_gpu_memory_allocated_mb"}
            hist_a = pd.read_csv(exp_a / "runs" / "scratchcnn_seed0" / "history.csv")
            cols = [c for c in hist_a.columns if c not in timing_cols]
            metrics_equal = True
            for col in cols:
                if hist_a[col].dtype.kind in "fc":
                    metrics_equal &= np.allclose(hist_a[col].values.astype(float),
                                                 hist_b[col].values.astype(float), atol=1e-12, rtol=0,
                                                 equal_nan=True)
                else:
                    metrics_equal &= hist_a[col].astype(str).tolist() == hist_b[col].astype(str).tolist()
            check("resume reproduces identical epoch metrics, best tracker and degradation fields",
                  metrics_equal)
            best_a = torch.load(exp_a / "runs" / "scratchcnn_seed0" / "best_model.pt",
                                map_location="cpu", weights_only=False)
            best_b = torch.load(run_dir_b / "best_model.pt", map_location="cpu", weights_only=False)
            weights_equal = all(torch.equal(best_a["model_state_dict"][k], best_b["model_state_dict"][k])
                                for k in best_a["model_state_dict"])
            check("resume reproduces identical best-model weights (RNG/generator/optimizer state)",
                  weights_equal and best_a["epoch"] == best_b["epoch"])

            preds_a = pd.read_csv(exp_a / "runs" / "scratchcnn_seed0" / "val_predictions.csv")
            preds_b = pd.read_csv(run_dir_b / "val_predictions.csv")
            check("resume reproduces identical validation predictions",
                  preds_a["candidate_id"].tolist() == preds_b["candidate_id"].tolist()
                  and np.allclose(preds_a[[f"prob_{i}" for i in range(10)]].values,
                                  preds_b[[f"prob_{i}" for i in range(10)]].values, atol=1e-12))

            # Required outputs & columns
            required_files = ["config.json", "history.csv", "best_model.pt", "last_checkpoint.pt",
                              "val_predictions.csv", "run_status.json"]
            check("all required run files exist",
                  all((run_dir_b / f).exists() for f in required_files)
                  and (exp_b / "experiment_log.csv").exists())
            required_pred_cols = ["candidate_id", "y_true", "y_pred", "confidence", "seed", "model",
                                  "checkpoint_epoch"] + [f"logits_{i}" for i in range(10)] + [f"prob_{i}" for i in range(10)]
            check("val_predictions.csv has required columns and 4 validation rows",
                  all(c in preds_b.columns for c in required_pred_cols) and len(preds_b) == 4
                  and preds_b["checkpoint_epoch"].iloc[0] == status_b["best_epoch"])
            hist_cols_required = ["epoch", "learning_rate", "train_loss", "train_macro_f1", "train_accuracy",
                                  "val_loss", "val_macro_f1", "val_accuracy", "epoch_time_sec",
                                  "train_val_macro_f1_gap", "best_validation_score", "best_epoch",
                                  "epochs_since_best", "is_best", "first_sustained_degradation_epoch"]
            check("history.csv has all required metric columns",
                  all(c in hist_b.columns for c in hist_cols_required))

            # Completed run is skipped and never overwritten
            hashes_before = {f: _sha(run_dir_b / f) for f in required_files}
            res_skip = train.run_training(experiments_dir=exp_b, **common)
            hashes_after = {f: _sha(run_dir_b / f) for f in required_files}
            check("completed run is skipped and outputs are not overwritten",
                  res_skip.get("skipped") is True and hashes_before == hashes_after)

            # verify_run_outputs and progress/runtime helpers
            checks = train.verify_run_outputs(exp_b, project_root=tmp)
            failed = [c for c in checks if not c["passed"]]
            check("verify_run_outputs passes all checks for the resumed run",
                  len(checks) > 0 and len(failed) == 0, f"n={len(checks)}, failed={failed[:2]}")
            prog = train.progress_table(exp_b)
            check("progress_table lists all six runs with completed status",
                  len(prog) == 6 and set(prog["run_id"]) == set(train.expected_run_ids())
                  and prog.loc[prog["run_id"] == "scratchcnn_seed0", "status"].iloc[0] == "completed")
            est = train.estimate_remaining_runtime(exp_b)
            scratch_row = est["table"].loc[est["table"]["model"] == "scratchcnn"].iloc[0]
            check("estimate_remaining_runtime uses measured epochs only (not fabricated)",
                  int(scratch_row["measured_epochs"]) == 2
                  and scratch_row["mean_epoch_time_sec"] is not None
                  and pd.isna(est["table"].loc[est["table"]["model"] == "resnet18", "mean_epoch_time_sec"].iloc[0])
                  and isinstance(est["message"], str) and len(est["message"]) > 0)
        finally:
            train.TRAINING_CONFIGS["scratchcnn"] = original_cfg


def test_epochs_since_best_nll_tie_regression() -> None:
    """Regression: equal Macro-F1 with lower NLL is a new best checkpoint -> counter resets.

    Scenario (through the real run_training loop, 5 tiny synthetic epochs):
      epoch 1: F1=0.80, NLL=0.60 -> best, counter 0
      epoch 2: F1=0.80, NLL=0.50 -> new best by NLL tie-break, counter 0
      epoch 3: F1=0.80, NLL=0.55 -> not best, counter 1
      epoch 4: F1=0.79, NLL=0.45 -> not best, counter 2
      epoch 5: F1=0.78, NLL=0.40 -> not best, counter 3 -> first_sustained_degradation_epoch = 5
    """
    print("\n== 7. Regression: epochs_since_best resets on NLL tie-break improvement ==")
    original_cfg = copy.deepcopy(train.TRAINING_CONFIGS["scratchcnn"])
    original_eval = train.evaluate_model
    scenario = [(0.80, 0.60), (0.80, 0.50), (0.80, 0.55), (0.79, 0.45), (0.78, 0.40)]
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = make_tiny_project(Path(tmp_str))
        try:
            train.TRAINING_CONFIGS["scratchcnn"]["epochs"] = 5
            train.TRAINING_CONFIGS["scratchcnn"]["t_max"] = 5
            calls = {"n": 0}

            def fake_evaluate(model, loader, device):
                result = original_eval(model, loader, device)
                idx = calls["n"]
                calls["n"] += 1
                # Each epoch: first call = train_eval_loader, second call = val_loader.
                if idx < 2 * len(scenario) and idx % 2 == 1:
                    f1, nll = scenario[idx // 2]
                    result = dict(result)
                    result["macro_f1"] = float(f1)
                    result["loss"] = float(nll)
                    result["accuracy"] = float(f1)
                return result

            train.evaluate_model = fake_evaluate
            exp = tmp / "exp_regression"
            train.run_training(
                model_name="scratchcnn", seed=0, project_root=tmp, experiments_dir=exp,
                data_root=tmp / "data", num_workers=0, device="cpu",
                expected_train_rows=None, expected_val_rows=None, verbose=False,
            )
            run_dir = exp / "runs" / "scratchcnn_seed0"
            hist = pd.read_csv(run_dir / "history.csv")
            status = train.read_json(run_dir / "run_status.json")
            best = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)

            counters = hist["epochs_since_best"].astype(int).tolist()
            check("regression: epochs_since_best == [0, 0, 1, 2, 3] (resets on NLL tie-break best)",
                  counters == [0, 0, 1, 2, 3], str(counters))
            check("regression: is_best == [True, True, False, False, False]",
                  hist["is_best"].astype(bool).tolist() == [True, True, False, False, False])
            check("regression: best checkpoint is epoch 2 (0.80 Macro-F1, 0.50 NLL)",
                  int(status["best_epoch"]) == 2
                  and abs(float(status["best_val_macro_f1"]) - 0.80) < 1e-12
                  and abs(float(status["best_val_nll"]) - 0.50) < 1e-12
                  and int(best["epoch"]) == 2
                  and abs(float(best["val_nll"]) - 0.50) < 1e-12)
            check("regression: first_sustained_degradation_epoch == 5",
                  int(status["first_sustained_degradation_epoch"]) == 5
                  and train.compute_first_sustained_degradation_epoch(
                      hist.to_dict(orient="records")) == 5
                  and hist["first_sustained_degradation_epoch"].astype(int).tolist() == [5, 5, 5, 5, 5])
            failed = [c for c in train.verify_run_outputs(exp, project_root=tmp) if not c["passed"]]
            check("regression: verify_run_outputs passes with injected scenario",
                  len(failed) == 0, str(failed[:2]))
        finally:
            train.evaluate_model = original_eval
            train.TRAINING_CONFIGS["scratchcnn"] = original_cfg


def test_stale_old_config_migration() -> None:
    """Old-config artifacts (partial or completed) are archived and never mixed or skipped."""
    print("\n== 8. Old-config (stale) artifacts: archive + fresh 5-epoch restart ==")
    original_cfg = copy.deepcopy(train.TRAINING_CONFIGS["scratchcnn"])
    new_hash = train.compute_config_hash("scratchcnn")
    check("approved scratchcnn epoch budget is 5 (t_max=5)",
          original_cfg["epochs"] == 5 and original_cfg["t_max"] == 5)
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = make_tiny_project(Path(tmp_str))
        try:
            # (A) Partially completed OLD-config run: 30-epoch budget, stopped after epoch 1.
            train.TRAINING_CONFIGS["scratchcnn"]["epochs"] = 30
            train.TRAINING_CONFIGS["scratchcnn"]["t_max"] = 30
            old_hash = train.compute_config_hash("scratchcnn")
            exp = tmp / "exp_stale_partial"
            train.run_training(
                model_name="scratchcnn", seed=0, project_root=tmp, experiments_dir=exp,
                data_root=tmp / "data", num_workers=0, device="cpu",
                expected_train_rows=None, expected_val_rows=None, verbose=False,
                _stop_after_epoch=1)
            run_dir = exp / "runs" / "scratchcnn_seed0"
            old_status = train.read_json(run_dir / "run_status.json")
            check("setup: partial old-config run (epochs=30, 1 epoch completed, different hash)",
                  old_status["total_epochs"] == 30 and old_status["completed_epochs"] == 1
                  and old_hash != new_hash and (run_dir / "last_checkpoint.pt").exists())

            train.TRAINING_CONFIGS["scratchcnn"] = copy.deepcopy(original_cfg)
            check("partial old-config run is NOT considered completed under new config",
                  not train.is_run_completed(run_dir))
            prog = train.progress_table(exp)
            check("progress_table marks partial old-config run as stale_old_config",
                  prog.loc[prog["run_id"] == "scratchcnn_seed0", "status"].iloc[0] == "stale_old_config")
            est = train.estimate_remaining_runtime(exp)
            scratch_row = est["table"].loc[est["table"]["model"] == "scratchcnn"].iloc[0]
            check("stale old history excluded from timing; remaining counted as 3 x 5 epochs",
                  int(scratch_row["measured_epochs"]) == 0
                  and int(scratch_row["remaining_epochs"]) == 15)

            res = train.run_training(
                model_name="scratchcnn", seed=0, project_root=tmp, experiments_dir=exp,
                data_root=tmp / "data", num_workers=0, device="cpu",
                expected_train_rows=None, expected_val_rows=None, verbose=False)
            hist = pd.read_csv(run_dir / "history.csv")
            cfg_new = train.read_json(run_dir / "config.json")
            st_new = train.read_json(run_dir / "run_status.json")
            archive_root = exp / "runs_archive"
            archived = [p for p in archive_root.iterdir()
                        if p.is_dir() and p.name.startswith("scratchcnn_seed0__oldcfg-")]
            check("stale partial old run archived (not deleted) with old checkpoint/config",
                  len(archived) == 1 and (archived[0] / "last_checkpoint.pt").exists()
                  and (archived[0] / "config.json").exists()
                  and train.read_json(archived[0] / "config.json")["config_hash"] == old_hash)
            check("fresh run under 5-epoch config: history epochs [1..5], new hash, no resume of old checkpoint",
                  res["status"] == "completed"
                  and hist["epoch"].astype(int).tolist() == [1, 2, 3, 4, 5]
                  and cfg_new["config_hash"] == new_hash
                  and cfg_new["training"]["epochs"] == 5
                  and cfg_new["training"]["t_max"] == 5
                  and st_new["total_epochs"] == 5 and st_new["completed_epochs"] == 5
                  and st_new["resume_count"] == 0)
            log = pd.read_csv(exp / "experiment_log.csv", dtype=str).fillna("")
            row = log[log["run_id"] == "scratchcnn_seed0"]
            sup = pd.read_csv(archive_root / "experiment_log_superseded.csv", dtype=str).fillna("")
            check("experiment_log reflects new 5-epoch config; old row preserved as superseded",
                  len(row) == 1 and row["config_hash"].iloc[0] == new_hash
                  and str(row["epochs"].iloc[0]) == "5" and row["status"].iloc[0] == "completed"
                  and len(sup) >= 1 and sup["config_hash"].iloc[0] == old_hash)

            # (B) Completed OLD-config run must not be skipped under the new config.
            exp2 = tmp / "exp_stale_completed"
            train.TRAINING_CONFIGS["scratchcnn"]["epochs"] = 1
            train.TRAINING_CONFIGS["scratchcnn"]["t_max"] = 1
            train.run_training(
                model_name="scratchcnn", seed=0, project_root=tmp, experiments_dir=exp2,
                data_root=tmp / "data", num_workers=0, device="cpu",
                expected_train_rows=None, expected_val_rows=None, verbose=False)
            run_dir2 = exp2 / "runs" / "scratchcnn_seed0"
            old_completed = train.read_json(run_dir2 / "run_status.json")
            train.TRAINING_CONFIGS["scratchcnn"] = copy.deepcopy(original_cfg)
            check("completed old-config run is NOT considered completed under new config",
                  old_completed["status"] == "completed" and not train.is_run_completed(run_dir2))
            prog2 = train.progress_table(exp2)
            check("progress_table marks completed old-config run as stale_old_config",
                  prog2.loc[prog2["run_id"] == "scratchcnn_seed0", "status"].iloc[0] == "stale_old_config")
            res2 = train.run_training(
                model_name="scratchcnn", seed=0, project_root=tmp, experiments_dir=exp2,
                data_root=tmp / "data", num_workers=0, device="cpu",
                expected_train_rows=None, expected_val_rows=None, verbose=False)
            hist2 = pd.read_csv(run_dir2 / "history.csv")
            archived2 = [p for p in (exp2 / "runs_archive").iterdir()
                         if p.is_dir() and p.name.startswith("scratchcnn_seed0__oldcfg-")]
            check("completed old run archived; fresh 5-epoch run trained and completed (not skipped)",
                  res2["status"] == "completed" and res2.get("skipped") is False
                  and hist2["epoch"].astype(int).tolist() == [1, 2, 3, 4, 5]
                  and len(archived2) == 1
                  and train.read_json(archived2[0] / "run_status.json")["status"] == "completed"
                  and train.read_json(archived2[0] / "run_status.json")["total_epochs"] == 1)
            failed2 = [c for c in train.verify_run_outputs(exp2, project_root=tmp) if not c["passed"]]
            check("verify_run_outputs passes on fresh 5-epoch run after archiving stale completed run",
                  len(failed2) == 0, str(failed2[:2]))
        finally:
            train.TRAINING_CONFIGS["scratchcnn"] = original_cfg


def main() -> int:
    t0 = time.time()
    test_architectures()
    test_config()
    test_metrics_and_helpers()
    test_manifests_and_dataset()
    test_reproducibility_and_output_check()
    test_resume_checkpointing_and_outputs()
    test_epochs_since_best_nll_tie_regression()
    test_stale_old_config_migration()
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed in {time.time() - t0:.1f}s")
    if n_fail:
        print("FAILED CHECKS:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(" -", name, detail)
        return 1
    print("ALL TECHNICAL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
