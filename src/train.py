"""Training pipeline for the approved E0 ScratchCNN and E1 ResNet-18 runs.

This module implements the frozen Stage 4B training configuration, deterministic
seeding, epoch-level metrics, atomic checkpointing, resume logic, logging and
run-verification helpers.  The phone test set is never referenced here; all
functions operate only on the frozen train/validation manifests.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src import config as config_module
from src import data as data_module
from src.config import CLASSES, CLASS_NAMES, SEEDS
from src.models import MODEL_NAMES, build_model, count_trainable_parameters

# ---------------------------------------------------------------------------
# Approved training configuration (Stage 4B Step 2). Amended 2026-12-20:
# epoch budget reduced to 5 epochs for both models (T_max=5) because of
# compute/time constraints — see docs/hypothesis_preregistration.md Amendment log.
# Do not change silently.
# ---------------------------------------------------------------------------
TRAINING_CONFIGS: dict[str, dict[str, Any]] = {
    "scratchcnn": {
        "model": "scratchcnn",
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 1e-4,
        "batch_size": 32,
        "shuffle": True,
        "drop_last": False,
        "loss": "CrossEntropyLoss",
        "epochs": 5,
        "scheduler": "CosineAnnealingLR",
        "t_max": 5,
        "eta_min": 1e-6,
        "precision": "fp32",
        "amp": False,
        "early_stopping": None,
        "seeds": [0, 1, 2],
    },
    "resnet18": {
        "model": "resnet18",
        "optimizer": "AdamW",
        "learning_rate": 1e-4,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weight_decay": 1e-4,
        "batch_size": 32,
        "shuffle": True,
        "drop_last": False,
        "loss": "CrossEntropyLoss",
        "epochs": 5,
        "scheduler": "CosineAnnealingLR",
        "t_max": 5,
        "eta_min": 1e-6,
        "precision": "fp32",
        "amp": False,
        "early_stopping": None,
        "seeds": [0, 1, 2],
    },
}

NUM_CLASSES = 10
FIXED_LABELS = list(range(NUM_CLASSES))
REQUIRED_SPLIT_COLUMNS = ["candidate_id", "class_id", "class_name", "source", "group_id", "image_path"]
EXPECTED_SPLIT_ROWS = {"train": 917, "validation": 229}
MIN_FREE_GB_DEFAULT = 1.0

HISTORY_COLUMNS = [
    "epoch",
    "learning_rate",
    "train_step_loss",
    "train_loss",
    "train_accuracy",
    "train_macro_f1",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
    "train_val_macro_f1_gap",
    "best_validation_score",
    "best_epoch",
    "epochs_since_best",
    "is_best",
    "epoch_time_sec",
    "train_time_sec",
    "train_eval_time_sec",
    "val_eval_time_sec",
    "train_throughput_img_s",
    "peak_gpu_memory_allocated_mb",
    "first_sustained_degradation_epoch",
]

LOG_COLUMNS = [
    "run_id",
    "model",
    "seed",
    "dataset_version",
    "config_hash",
    "learning_rate",
    "batch_size",
    "epochs",
    "best_epoch",
    "validation_macro_f1",
    "validation_accuracy",
    "training_time_sec",
    "checkpoint_path",
    "environment",
    "hardware",
    "status",
    "notes",
]

VAL_PREDICTION_COLUMNS = (
    ["candidate_id", "y_true", "y_pred", "confidence"]
    + [f"logits_{c}" for c in range(NUM_CLASSES)]
    + [f"prob_{c}" for c in range(NUM_CLASSES)]
    + ["seed", "model", "checkpoint_epoch"]
)


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_run_config(model_name: str, seed: int) -> dict[str, Any]:
    """Return a deep copy of the approved config plus seed/run_id/config_hash."""
    if model_name not in TRAINING_CONFIGS:
        raise ValueError(f"Unknown model_name={model_name!r}; expected one of {tuple(TRAINING_CONFIGS)}")
    if int(seed) not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}, got {seed}")
    cfg = copy.deepcopy(TRAINING_CONFIGS[model_name])
    cfg["seed"] = int(seed)
    cfg["run_id"] = f"{model_name}_seed{int(seed)}"
    cfg["config_hash"] = compute_config_hash(model_name)
    return cfg


def compute_config_hash(model_name: str) -> str:
    """SHA-256 of the approved hyperparameters (excluding the seeds list)."""
    params = {k: v for k, v in TRAINING_CONFIGS[model_name].items() if k != "seeds"}
    payload = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_dataset_version(train_manifest_path: str | Path, val_manifest_path: str | Path) -> str:
    """Short deterministic identifier of the frozen manifests used for a run."""
    tr = data_module.sha256_file(train_manifest_path)[:8]
    va = data_module.sha256_file(val_manifest_path)[:8]
    return f"train-{tr}_val-{va}"


def expected_run_ids() -> list[str]:
    return [f"{m}_seed{s}" for m in MODEL_NAMES for s in SEEDS]


# ---------------------------------------------------------------------------
# Environment and diagnostics
# ---------------------------------------------------------------------------
def get_git_commit(project_root: str | Path | None = None) -> str | None:
    try:
        cwd = str(project_root) if project_root is not None else None
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def get_environment_info() -> dict[str, Any]:
    """Versions and GPU diagnostics recorded with every run."""
    try:
        import torchvision

        tv_version = torchvision.__version__
    except Exception:
        tv_version = None
    info: dict[str, Any] = {
        "environment": config_module.ENVIRONMENT,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torchvision": tv_version,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "mps_available": bool(torch.backends.mps.is_available()),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "nvidia_smi": "unavailable",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_total_memory_gb"] = round(props.total_memory / 1e9, 2)
        try:
            out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
            info["nvidia_smi"] = out.stdout.strip() if out.returncode == 0 else f"unavailable (returncode {out.returncode})"
        except Exception as exc:  # pragma: no cover - depends on runtime
            info["nvidia_smi"] = f"unavailable ({type(exc).__name__})"
    return info


def environment_summary(info: dict[str, Any] | None = None) -> tuple[str, str]:
    """Return (environment_string, hardware_string) for the experiment log."""
    info = info or get_environment_info()
    env = (f"{info.get('environment')}; python={info.get('python')}; torch={info.get('torch')}; "
           f"torchvision={info.get('torchvision')}; cuda={info.get('cuda_version')}")
    if info.get("gpu_name"):
        hardware = f"{info['gpu_name']} ({info.get('gpu_total_memory_gb')} GB)"
    else:
        hardware = f"CPU ({info.get('machine')})"
    return env, hardware


def check_output_root(output_root: str | Path, min_free_gb: float = MIN_FREE_GB_DEFAULT) -> dict[str, Any]:
    """Check that the persistent output directory exists/is writable and has space.

    Never raises: returns a dict with ok/writable/free_gb/message so the
    notebook can print a clear failure and stop.
    """
    path = Path(output_root)
    info: dict[str, Any] = {
        "path": str(path),
        "ok": False,
        "exists_before": path.exists(),
        "created": False,
        "writable": False,
        "free_gb": None,
        "required_free_gb": float(min_free_gb),
        "message": "",
    }
    try:
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            info["created"] = True
        if not path.is_dir():
            info["message"] = "output path exists but is not a directory"
            return info
        probe = path / f".write_probe_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        info["writable"] = True
        usage = shutil.disk_usage(path)
        info["free_gb"] = round(usage.free / 1e9, 3)
        if usage.free < min_free_gb * 1e9:
            info["message"] = f"not enough free space: {info['free_gb']} GB < {min_free_gb} GB"
            return info
        info["ok"] = True
        info["message"] = "output directory is available, writable and has enough free space"
    except Exception as exc:  # pragma: no cover - depends on filesystem
        info["message"] = f"{type(exc).__name__}: {exc}"
    return info


# ---------------------------------------------------------------------------
# Atomic I/O helpers
# ---------------------------------------------------------------------------
def _atomic_write_text(text: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_json(obj: Any, path: str | Path) -> None:
    _atomic_write_text(json.dumps(obj, indent=2, default=str), path)


def atomic_write_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_json(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Manifests, dataset and DataLoader
# ---------------------------------------------------------------------------
def resolve_manifest_image_path(image_path: str | Path, project_root: str | Path,
                                data_root: str | Path | None = None) -> Path:
    """Resolve a manifest image path relative to the repo or a separate data/ root."""
    p = Path(image_path)
    if p.is_absolute():
        return p
    if data_root is not None and p.parts and p.parts[0] == "data":
        return Path(data_root).joinpath(*p.parts[1:])
    return Path(project_root) / p


def load_split_manifest(path: str | Path) -> pd.DataFrame:
    """Read a frozen split manifest (train.csv or val.csv)."""
    return data_module.load_training_manifest(path)


def validate_split_manifest(df: pd.DataFrame, project_root: str | Path | None = None,
                            data_root: str | Path | None = None, name: str = "split",
                            require_files: bool = True, expected_rows: int | None = None) -> dict[str, Any]:
    """Validate a frozen train/validation manifest without modifying it."""
    missing_cols = [c for c in REQUIRED_SPLIT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name}: missing required columns {missing_cols}")
    if expected_rows is not None and len(df) != int(expected_rows):
        raise ValueError(f"{name}: expected {expected_rows} rows, found {len(df)}")
    if not df["candidate_id"].is_unique:
        raise ValueError(f"{name}: duplicate candidate_id values")
    class_ids = df["class_id"].astype(int)
    if not class_ids.between(0, NUM_CLASSES - 1).all():
        raise ValueError(f"{name}: class_id outside 0..{NUM_CLASSES - 1}")
    mapped = class_ids.map(CLASSES)
    if not (mapped == df["class_name"]).all():
        raise ValueError(f"{name}: class_name does not match the fixed class mapping for class_id")

    missing_files = []
    for raw_path in df["image_path"].astype(str):
        parts = Path(raw_path).parts
        if "test_phone" in parts:
            raise ValueError(f"{name}: phone test path found in training manifest: {raw_path}")
        if require_files:
            resolved = resolve_manifest_image_path(raw_path, project_root, data_root)
            if not resolved.exists():
                missing_files.append(str(resolved))
    if missing_files:
        raise FileNotFoundError(f"{name}: {len(missing_files)} image file(s) missing; first={missing_files[0]}")

    counts = df["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0).astype(int).to_dict()
    return {"name": name, "rows": int(len(df)), "class_counts": counts}


class ManifestImageDataset(Dataset):
    """Dataset backed by a frozen manifest row; returns (image_tensor, label, index)."""

    def __init__(self, manifest: pd.DataFrame, project_root: str | Path, transform,
                 data_root: str | Path | None = None):
        self.manifest = manifest.reset_index(drop=True)
        self.candidate_ids = self.manifest["candidate_id"].astype(str).tolist()
        self.labels = self.manifest["class_id"].astype(int).tolist()
        self.image_paths = [
            resolve_manifest_image_path(p, project_root, data_root)
            for p in self.manifest["image_path"].astype(str)
        ]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        with Image.open(self.image_paths[index]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index]), int(index)


def seed_worker(worker_id: int) -> None:
    """Seed NumPy/Python in DataLoader workers deterministically (PyTorch pattern)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloaders(train_df: pd.DataFrame, val_df: pd.DataFrame, project_root: str | Path,
                     batch_size: int, seed: int, data_root: str | Path | None = None,
                     num_workers: int = 0) -> dict[str, Any]:
    """Build train (augmented) and deterministic eval train/val DataLoaders.

    The training DataLoader uses a dedicated seeded torch.Generator; its state
    is saved in last_checkpoint.pt and restored on resume.  Evaluation loaders
    use the frozen deterministic eval transform and no shuffle.
    """
    train_transform = data_module.build_train_transform()
    eval_transform = data_module.build_eval_transform()
    train_dataset = ManifestImageDataset(train_df, project_root, train_transform, data_root)
    train_eval_dataset = ManifestImageDataset(train_df, project_root, eval_transform, data_root)
    val_dataset = ManifestImageDataset(val_df, project_root, eval_transform, data_root)

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    pin = bool(torch.cuda.is_available())
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=False,
        num_workers=num_workers, generator=generator, worker_init_fn=seed_worker,
        pin_memory=pin,
    )
    train_eval_loader = DataLoader(
        train_eval_dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, worker_init_fn=seed_worker, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, worker_init_fn=seed_worker, pin_memory=pin,
    )
    return {
        "train_loader": train_loader,
        "train_eval_loader": train_eval_loader,
        "val_loader": val_loader,
        "train_generator": generator,
        "train_dataset": train_dataset,
        "train_eval_dataset": train_eval_dataset,
        "val_dataset": val_dataset,
    }


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch CPU/CUDA and set deterministic cuDNN flags."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False


def capture_rng_state() -> dict[str, Any]:
    """Capture Python/NumPy/PyTorch CPU/CUDA RNG states for resume."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states captured by capture_rng_state()."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("torch_cuda") is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG states but CUDA is not available")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


# ---------------------------------------------------------------------------
# Metrics and evaluation
# ---------------------------------------------------------------------------
def compute_classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    """NLL, accuracy and macro-F1 over the fixed labels [0..9] (zero_division=0)."""
    logits64 = logits.detach().double().cpu()
    labels_cpu = labels.detach().long().cpu()
    probs = torch.softmax(logits64, dim=1)
    nll = float(nn.functional.cross_entropy(logits64, labels_cpu, reduction="mean").item())
    preds = logits64.argmax(dim=1)
    accuracy = float((preds == labels_cpu).float().mean().item())
    macro_f1 = float(f1_score(labels_cpu.numpy(), preds.numpy(), labels=FIXED_LABELS,
                              average="macro", zero_division=0))
    return {"loss": nll, "accuracy": accuracy, "macro_f1": macro_f1, "probs": probs, "preds": preds}


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    """Deterministic evaluation pass (model.eval(), no augmentation randomness)."""
    model.eval()
    logits_parts, label_parts, index_parts = [], [], []
    for images, labels, indices in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        logits_parts.append(logits.detach().float().cpu())
        label_parts.append(labels.detach().long().cpu())
        index_parts.append(indices.detach().long().cpu())
    logits = torch.cat(logits_parts, dim=0)
    labels = torch.cat(label_parts, dim=0)
    indices = torch.cat(index_parts, dim=0)
    metrics = compute_classification_metrics(logits, labels)
    return {
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "logits": logits,
        "labels": labels,
        "indices": indices,
        "probs": metrics["probs"],
        "preds": metrics["preds"],
    }


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    criterion: nn.Module, device: torch.device) -> float:
    """One training epoch with the frozen train augmentations (model.train(), FP32)."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
    return total_loss / max(1, total_samples)


def is_better_checkpoint(val_macro_f1: float, val_nll: float,
                         best_macro_f1: float | None, best_nll: float | None) -> bool:
    """Approved checkpoint rule: max macro-F1, tie -> lower NLL, tie -> earlier epoch."""
    if best_macro_f1 is None:
        return True
    if val_macro_f1 > best_macro_f1:
        return True
    if val_macro_f1 == best_macro_f1 and (best_nll is None or val_nll < best_nll):
        return True
    return False


def select_best_row_from_history(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Apply the checkpoint rule to history rows (used for verification)."""
    best = None
    for row in sorted(rows, key=lambda r: int(r["epoch"])):
        if best is None or is_better_checkpoint(float(row["val_macro_f1"]), float(row["val_loss"]),
                                                float(best["val_macro_f1"]), float(best["val_loss"])):
            best = row
    return best


def compute_first_sustained_degradation_epoch(rows: list[dict[str, Any]]) -> int | None:
    """First epoch where epochs_since_best >= 3 (descriptive only; never early stopping)."""
    for row in sorted(rows, key=lambda r: int(r["epoch"])):
        if int(row["epochs_since_best"]) >= 3:
            return int(row["epoch"])
    return None


def history_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for column in HISTORY_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
    df = df[HISTORY_COLUMNS].sort_values("epoch").reset_index(drop=True)
    first = compute_first_sustained_degradation_epoch(rows)
    df["first_sustained_degradation_epoch"] = first if first is not None else np.nan
    return df


def write_history(path: str | Path, rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = history_dataframe(rows)
    atomic_write_dataframe(df, path)
    return df


def build_val_predictions_df(eval_result: dict[str, Any], val_dataset: ManifestImageDataset,
                             model_name: str, seed: int, checkpoint_epoch: int) -> pd.DataFrame:
    """Validation predictions of the best checkpoint, ready for later analysis."""
    logits = eval_result["logits"].numpy()
    probs = eval_result["probs"].numpy()
    labels = eval_result["labels"].numpy().astype(int)
    preds = eval_result["preds"].numpy().astype(int)
    indices = eval_result["indices"].numpy().astype(int)
    data: dict[str, Any] = {
        "candidate_id": [val_dataset.candidate_ids[i] for i in indices],
        "y_true": labels,
        "y_pred": preds,
        "confidence": probs.max(axis=1),
    }
    for c in range(NUM_CLASSES):
        data[f"logits_{c}"] = logits[:, c]
    for c in range(NUM_CLASSES):
        data[f"prob_{c}"] = probs[:, c]
    data["seed"] = np.full(len(labels), int(seed), dtype=int)
    data["model"] = [model_name] * len(labels)
    data["checkpoint_epoch"] = np.full(len(labels), int(checkpoint_epoch), dtype=int)
    return pd.DataFrame(data)[VAL_PREDICTION_COLUMNS]


# ---------------------------------------------------------------------------
# Run directories, status and experiment log
# ---------------------------------------------------------------------------
def run_directory(experiments_dir: str | Path, model_name: str, seed: int) -> Path:
    return Path(experiments_dir) / "runs" / f"{model_name}_seed{int(seed)}"


def parse_run_id(run_id: str) -> tuple[str | None, int | None]:
    """Parse 'scratchcnn_seed0' -> ('scratchcnn', 0); (None, None) if invalid."""
    if "_seed" not in run_id:
        return None, None
    model_name, seed_str = run_id.rsplit("_seed", 1)
    try:
        seed = int(seed_str)
    except ValueError:
        return None, None
    if model_name not in TRAINING_CONFIGS or seed not in SEEDS:
        return None, None
    return model_name, seed


def existing_run_config_info(run_dir: str | Path) -> dict[str, Any]:
    """Read identifying config info of an existing run dir without loading checkpoints."""
    run_dir = Path(run_dir)
    info: dict[str, Any] = {"config_hash": None, "total_epochs": None,
                            "seed": None, "model": None, "status": None}
    cfg_record = read_json(run_dir / "config.json")
    if isinstance(cfg_record, dict):
        info["config_hash"] = cfg_record.get("config_hash")
        info["seed"] = cfg_record.get("seed")
        info["model"] = cfg_record.get("model")
        training = cfg_record.get("training") or {}
        if isinstance(training, dict) and training.get("epochs") is not None:
            info["total_epochs"] = int(training["epochs"])
    status = read_json(run_dir / "run_status.json")
    if isinstance(status, dict):
        info["status"] = status.get("status")
        if info["config_hash"] is None:
            info["config_hash"] = status.get("config_hash")
        if info["total_epochs"] is None and status.get("total_epochs") is not None:
            info["total_epochs"] = int(status["total_epochs"])
    return info


def run_dir_is_current_config(run_dir: str | Path, model_name: str, seed: int) -> bool:
    """True if an existing run directory belongs to the current approved config."""
    info = existing_run_config_info(run_dir)
    total = int(TRAINING_CONFIGS[model_name]["epochs"])
    return bool(
        info["config_hash"] == compute_config_hash(model_name)
        and info["total_epochs"] == total
        and info["model"] in (None, model_name)
        and info["seed"] in (None, int(seed))
    )


def run_dir_is_stale(run_dir: str | Path) -> bool:
    """True for a non-empty run directory created with a different (old) config."""
    run_dir = Path(run_dir)
    model_name, seed = parse_run_id(run_dir.name)
    if model_name is None or not run_dir.exists() or not any(run_dir.iterdir()):
        return False
    return not run_dir_is_current_config(run_dir, model_name, seed)


def archive_stale_run(experiments_dir: str | Path, run_dir: str | Path, run_id: str,
                      old_config_hash: str | None = None) -> Path:
    """Move old-configuration artifacts to experiments/runs_archive/ (never deletes them)."""
    experiments_dir = Path(experiments_dir)
    run_dir = Path(run_dir)
    archive_root = experiments_dir / "runs_archive"
    archive_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = (old_config_hash or "unknown")[:8]
    dest = archive_root / f"{run_id}__oldcfg-{tag}__{stamp}"
    suffix = 1
    while dest.exists():
        dest = archive_root / f"{run_id}__oldcfg-{tag}__{stamp}_{suffix}"
        suffix += 1
    # Preserve the old experiment_log row before the new run overwrites it.
    log_path = experiments_dir / "experiment_log.csv"
    if log_path.exists():
        try:
            log_df = pd.read_csv(log_path, dtype=str).fillna("")
            old_rows = log_df[log_df["run_id"] == run_id].copy()
            if len(old_rows):
                old_rows["archived_at_utc"] = utc_now()
                old_rows["archive_dir"] = f"runs_archive/{dest.name}"
                superseded_path = archive_root / "experiment_log_superseded.csv"
                if superseded_path.exists():
                    previous = pd.read_csv(superseded_path, dtype=str).fillna("")
                    old_rows = pd.concat([previous, old_rows], ignore_index=True)
                atomic_write_dataframe(old_rows, superseded_path)
        except Exception:
            pass
    shutil.move(str(run_dir), str(dest))
    return dest


def is_run_completed(run_dir: str | Path) -> bool:
    """True only if the run completed under the CURRENT approved config for its run_id."""
    run_dir = Path(run_dir)
    model_name, seed = parse_run_id(run_dir.name)
    if model_name is None:
        return False
    status = read_json(run_dir / "run_status.json")
    if not (status and status.get("status") == "completed" and (run_dir / "best_model.pt").exists()):
        return False
    cfg_record = read_json(run_dir / "config.json") or {}
    total = int(TRAINING_CONFIGS[model_name]["epochs"])
    expected_hash = compute_config_hash(model_name)
    return bool(
        cfg_record.get("config_hash") == expected_hash
        and cfg_record.get("model") == model_name
        and int(cfg_record.get("seed", -1)) == int(seed)
        and status.get("config_hash") == expected_hash
        and int(status.get("total_epochs", -1)) == total
        and int(status.get("completed_epochs", -1)) == total
    )


def update_experiment_log(experiments_dir: str | Path, run_id: str, updates: dict[str, Any]) -> None:
    path = Path(experiments_dir) / "experiment_log.csv"
    if path.exists():
        df = pd.read_csv(path, dtype=str).fillna("")
    else:
        df = pd.DataFrame(columns=LOG_COLUMNS)
    for column in LOG_COLUMNS:
        if column not in df.columns:
            df[column] = ""

    def fmt(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, float):
            return "" if not math.isfinite(value) else f"{value:.6f}"
        return str(value)

    mask = df["run_id"] == run_id
    if mask.any():
        idx = df.index[mask][0]
        for key, value in updates.items():
            if key in LOG_COLUMNS:
                df.loc[idx, key] = fmt(value)
    else:
        row = {c: "" for c in LOG_COLUMNS}
        row["run_id"] = run_id
        for key, value in updates.items():
            if key in LOG_COLUMNS:
                row[key] = fmt(value)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    atomic_write_dataframe(df[LOG_COLUMNS], path)


# ---------------------------------------------------------------------------
# Main training / resume routine
# ---------------------------------------------------------------------------
def run_training(model_name: str, seed: int, project_root: str | Path, experiments_dir: str | Path,
                 data_root: str | Path | None = None, num_workers: int = 0,
                 device: str | torch.device | None = None,
                 train_manifest_path: str | Path | None = None,
                 val_manifest_path: str | Path | None = None,
                 expected_train_rows: int | None = 917, expected_val_rows: int | None = 229,
                 verbose: bool = True, _stop_after_epoch: int | None = None) -> dict[str, Any]:
    """Train one run with epoch-level evaluation, checkpointing and resume.

    - Completed runs are skipped and never overwritten.
    - An interrupted run resumes from last_checkpoint.pt (model, optimizer,
      scheduler, all RNG states, DataLoader generator state, best tracker).
    - _stop_after_epoch is a test-only hook to create a resumable interruption;
      it is never used by the notebook.
    """
    project_root = Path(project_root)
    experiments_dir = Path(experiments_dir)
    cfg = get_run_config(model_name, seed)
    run_id = cfg["run_id"]
    total_epochs = int(cfg["epochs"])
    run_dir = run_directory(experiments_dir, model_name, seed)
    paths = {
        "config": run_dir / "config.json",
        "history": run_dir / "history.csv",
        "best_model": run_dir / "best_model.pt",
        "last_checkpoint": run_dir / "last_checkpoint.pt",
        "val_predictions": run_dir / "val_predictions.csv",
        "status": run_dir / "run_status.json",
    }
    archived_dir: Path | None = None
    if run_dir.exists() and any(run_dir.iterdir()) and not run_dir_is_current_config(run_dir, model_name, seed):
        old_info = existing_run_config_info(run_dir)
        archived_dir = archive_stale_run(experiments_dir, run_dir, run_id, old_info.get("config_hash"))
        if verbose:
            print(f"[archive] {run_id}: existing artifacts belong to a different configuration "
                  f"(config_hash={old_info.get('config_hash')}, epochs={old_info.get('total_epochs')}); "
                  f"moved to {archived_dir.relative_to(experiments_dir)}. Starting fresh with epochs={total_epochs}.")
    run_dir.mkdir(parents=True, exist_ok=True)

    status = read_json(paths["status"])
    if status is not None and status.get("status") == "completed":
        if not paths["best_model"].exists():
            raise RuntimeError(f"{run_id}: status is completed but best_model.pt is missing")
        if not is_run_completed(run_dir):
            raise RuntimeError(f"{run_id}: status is completed but the run does not match the current approved configuration")
        if verbose:
            print(f"[skip] {run_id} is already completed under the current configuration "
                  f"(best epoch {status.get('best_epoch')}, val macro-F1 {status.get('best_val_macro_f1')}); not overwriting.")
        return {
            "run_id": run_id, "model": model_name, "seed": int(seed), "status": "completed",
            "skipped": True, "best_epoch": status.get("best_epoch"),
            "best_val_macro_f1": status.get("best_val_macro_f1"),
            "best_val_nll": status.get("best_val_nll"),
        }

    if train_manifest_path is None:
        train_manifest_path = project_root / "data" / "manifests" / "train.csv"
    if val_manifest_path is None:
        val_manifest_path = project_root / "data" / "manifests" / "val.csv"
    train_df = load_split_manifest(train_manifest_path)
    val_df = load_split_manifest(val_manifest_path)
    validate_split_manifest(train_df, project_root, data_root, name="train", require_files=True,
                            expected_rows=expected_train_rows)
    validate_split_manifest(val_df, project_root, data_root, name="validation", require_files=True,
                            expected_rows=expected_val_rows)
    dataset_version = compute_dataset_version(train_manifest_path, val_manifest_path)

    env_info = get_environment_info()
    env_string, hardware_string = environment_summary(env_info)
    if paths["config"].exists():
        saved_cfg = read_json(paths["config"])
        if (saved_cfg.get("config_hash") != cfg["config_hash"]
                or int(saved_cfg.get("seed", -1)) != int(seed)
                or saved_cfg.get("model") != model_name):
            raise RuntimeError(f"{run_id}: existing config.json does not match the approved configuration")
    else:
        config_record = {
            "run_id": run_id,
            "model": model_name,
            "seed": int(seed),
            "training": TRAINING_CONFIGS[model_name],
            "config_hash": cfg["config_hash"],
            "dataset_version": dataset_version,
            "git_commit": get_git_commit(project_root),
            "environment": env_info,
            "created_at_utc": utc_now(),
        }
        atomic_write_json(config_record, paths["config"])

    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")

    set_global_seed(seed)
    model = build_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
        eps=cfg["eps"], weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["t_max"], eta_min=cfg["eta_min"]
    )
    loaders = make_dataloaders(train_df, val_df, project_root, batch_size=cfg["batch_size"],
                               seed=seed, data_root=data_root, num_workers=num_workers)
    train_loader = loaders["train_loader"]
    train_eval_loader = loaders["train_eval_loader"]
    val_loader = loaders["val_loader"]
    train_generator = loaders["train_generator"]
    train_dataset = loaders["train_dataset"]
    val_dataset = loaders["val_dataset"]

    start_epoch = 1
    best_val_macro_f1: float | None = None
    best_val_nll: float | None = None
    best_val_accuracy: float | None = None
    best_epoch: int | None = None
    epochs_since_best = 0
    first_sustained_degradation_epoch: int | None = None
    history_rows: list[dict[str, Any]] = []
    total_time_sec = 0.0
    checkpoint_time_sec_total = 0.0
    resume_count = 0

    if paths["last_checkpoint"].exists():
        ckpt = torch.load(paths["last_checkpoint"], map_location="cpu", weights_only=False)
        if (ckpt.get("config_hash") != cfg["config_hash"] or ckpt.get("model") != model_name
                or int(ckpt.get("seed", -1)) != int(seed)
                or int(ckpt.get("total_epochs", -1)) != total_epochs):
            raise RuntimeError(f"{run_id}: last_checkpoint.pt does not match the approved configuration")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        restore_rng_state(ckpt["rng_state"])
        train_generator.set_state(ckpt["train_generator_state"])
        start_epoch = int(ckpt["completed_epoch"]) + 1
        best_val_macro_f1 = ckpt.get("best_val_macro_f1")
        best_val_nll = ckpt.get("best_val_nll")
        best_val_accuracy = ckpt.get("best_val_accuracy")
        best_epoch = ckpt.get("best_epoch")
        epochs_since_best = int(ckpt.get("epochs_since_best", 0))
        first_sustained_degradation_epoch = ckpt.get("first_sustained_degradation_epoch")
        history_rows = list(ckpt.get("history_rows", []))
        total_time_sec = float(ckpt.get("total_time_sec", 0.0))
        checkpoint_time_sec_total = float(ckpt.get("checkpoint_time_sec_total", 0.0))
        resume_count = int((status or {}).get("resume_count", 0)) + 1
        write_history(paths["history"], history_rows)
        if verbose:
            print(f"[resume] {run_id}: resumed from completed epoch {start_epoch - 1}/{total_epochs} "
                  f"(resume #{resume_count})")

    status_data: dict[str, Any] = {
        "run_id": run_id,
        "model": model_name,
        "seed": int(seed),
        "status": "running",
        "config_hash": cfg["config_hash"],
        "dataset_version": dataset_version,
        "started_at_utc": (status or {}).get("started_at_utc") or utc_now(),
        "updated_at_utc": utc_now(),
        "finished_at_utc": None,
        "completed_epochs": start_epoch - 1,
        "total_epochs": total_epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "best_val_nll": best_val_nll,
        "best_val_accuracy": best_val_accuracy,
        "first_sustained_degradation_epoch": first_sustained_degradation_epoch,
        "total_time_sec": total_time_sec,
        "checkpoint_save_time_sec_total": checkpoint_time_sec_total,
        "peak_gpu_memory_allocated_mb": None,
        "peak_gpu_memory_reserved_mb": None,
        "resume_count": resume_count,
        "trainable_parameters": count_trainable_parameters(model),
        "error": None,
    }
    atomic_write_json(status_data, paths["status"])
    update_experiment_log(experiments_dir, run_id, {
        "model": model_name, "seed": int(seed), "dataset_version": dataset_version,
        "config_hash": cfg["config_hash"], "learning_rate": cfg["learning_rate"],
        "batch_size": cfg["batch_size"], "epochs": total_epochs,
        "checkpoint_path": f"runs/{run_id}/best_model.pt",
        "environment": env_string, "hardware": hardware_string, "status": "running",
        # Clear stale derived fields from any previous/old-config row until this run reports them.
        "best_epoch": None, "validation_macro_f1": None, "validation_accuracy": None,
        "training_time_sec": None,
        "notes": (f"restarted after archiving old-config run to {archived_dir.relative_to(experiments_dir)}"
                  if archived_dir is not None else ""),
    })

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            lr_used = float(optimizer.param_groups[0]["lr"])
            t0 = time.perf_counter()
            train_step_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            train_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            train_eval = evaluate_model(model, train_eval_loader, device)
            train_eval_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            val_eval = evaluate_model(model, val_loader, device)
            val_eval_time = time.perf_counter() - t0

            val_f1 = float(val_eval["macro_f1"])
            val_nll = float(val_eval["loss"])
            val_acc = float(val_eval["accuracy"])
            prev_best_f1 = best_val_macro_f1
            prev_best_nll = best_val_nll
            is_best_checkpoint = is_better_checkpoint(val_f1, val_nll, prev_best_f1, prev_best_nll)
            # epochs_since_best resets whenever the checkpoint improves under the approved
            # rule (max Macro-F1; tie -> lower NLL; tie -> earlier epoch), not only on a
            # strict Macro-F1 increase.
            if is_best_checkpoint:
                epochs_since_best = 0
            else:
                epochs_since_best += 1
            if is_best_checkpoint:
                best_val_macro_f1 = val_f1
                best_val_nll = val_nll
                best_val_accuracy = val_acc
                best_epoch = int(epoch)
            if first_sustained_degradation_epoch is None and epochs_since_best >= 3:
                first_sustained_degradation_epoch = int(epoch)

            scheduler.step()

            epoch_time = train_time + train_eval_time + val_eval_time
            total_time_sec += epoch_time
            peak_alloc_mb = None
            peak_reserved_mb = None
            if device.type == "cuda":
                peak_alloc_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                peak_reserved_mb = float(torch.cuda.max_memory_reserved(device) / (1024 ** 2))

            row: dict[str, Any] = {
                "epoch": int(epoch),
                "learning_rate": lr_used,
                "train_step_loss": float(train_step_loss),
                "train_loss": float(train_eval["loss"]),
                "train_accuracy": float(train_eval["accuracy"]),
                "train_macro_f1": float(train_eval["macro_f1"]),
                "val_loss": val_nll,
                "val_accuracy": val_acc,
                "val_macro_f1": val_f1,
                "train_val_macro_f1_gap": float(train_eval["macro_f1"] - val_f1),
                "best_validation_score": float(best_val_macro_f1),
                "best_epoch": int(best_epoch),
                "epochs_since_best": int(epochs_since_best),
                "is_best": bool(is_best_checkpoint),
                "epoch_time_sec": float(epoch_time),
                "train_time_sec": float(train_time),
                "train_eval_time_sec": float(train_eval_time),
                "val_eval_time_sec": float(val_eval_time),
                "train_throughput_img_s": float(len(train_dataset) / train_time) if train_time > 0 else None,
                "peak_gpu_memory_allocated_mb": peak_alloc_mb,
                "first_sustained_degradation_epoch": first_sustained_degradation_epoch,
                "best_val_nll": float(best_val_nll),
            }
            history_rows.append(row)

            ckpt_t0 = time.perf_counter()
            if is_best_checkpoint:
                best_obj = {
                    "model": model_name,
                    "seed": int(seed),
                    "epoch": int(epoch),
                    "val_macro_f1": val_f1,
                    "val_nll": val_nll,
                    "val_accuracy": val_acc,
                    "config_hash": cfg["config_hash"],
                    "dataset_version": dataset_version,
                    "model_state_dict": model.state_dict(),
                }
                atomic_torch_save(best_obj, paths["best_model"])

            last_obj = {
                "model": model_name,
                "seed": int(seed),
                "config_hash": cfg["config_hash"],
                "dataset_version": dataset_version,
                "completed_epoch": int(epoch),
                "total_epochs": total_epochs,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "rng_state": capture_rng_state(),
                "train_generator_state": train_generator.get_state(),
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_nll": best_val_nll,
                "best_val_accuracy": best_val_accuracy,
                "best_epoch": best_epoch,
                "epochs_since_best": int(epochs_since_best),
                "first_sustained_degradation_epoch": first_sustained_degradation_epoch,
                "history_rows": history_rows,
                "total_time_sec": total_time_sec,
                "checkpoint_time_sec_total": checkpoint_time_sec_total,
            }
            atomic_torch_save(last_obj, paths["last_checkpoint"])
            checkpoint_time_sec_total += time.perf_counter() - ckpt_t0

            write_history(paths["history"], history_rows)
            status_data.update({
                "status": "running",
                "updated_at_utc": utc_now(),
                "completed_epochs": int(epoch),
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_nll": best_val_nll,
                "best_val_accuracy": best_val_accuracy,
                "first_sustained_degradation_epoch": first_sustained_degradation_epoch,
                "total_time_sec": float(total_time_sec),
                "checkpoint_save_time_sec_total": float(checkpoint_time_sec_total),
                "peak_gpu_memory_allocated_mb": peak_alloc_mb,
                "peak_gpu_memory_reserved_mb": peak_reserved_mb,
            })
            atomic_write_json(status_data, paths["status"])

            if verbose:
                print(f"[{run_id}] epoch {epoch:02d}/{total_epochs} | lr {lr_used:.2e} | "
                      f"train loss {train_eval['loss']:.4f} f1 {train_eval['macro_f1']:.4f} | "
                      f"val loss {val_nll:.4f} f1 {val_f1:.4f} | best {best_val_macro_f1:.4f} @ep {best_epoch} | "
                      f"epoch_time {epoch_time:.1f}s")

            if _stop_after_epoch is not None and epoch >= int(_stop_after_epoch) and epoch < total_epochs:
                status_data.update({"status": "interrupted", "updated_at_utc": utc_now()})
                atomic_write_json(status_data, paths["status"])
                update_experiment_log(experiments_dir, run_id, {
                    "status": "interrupted", "notes": f"stopped after epoch {epoch} (test hook)",
                    "training_time_sec": total_time_sec,
                })
                if verbose:
                    print(f"[interrupted] {run_id}: stopped after epoch {epoch}; last_checkpoint.pt saved for resume.")
                return {"run_id": run_id, "model": model_name, "seed": int(seed),
                        "status": "interrupted", "completed_epochs": int(epoch),
                        "best_epoch": best_epoch, "best_val_macro_f1": best_val_macro_f1}

        # ---- Completion: validation predictions from the best checkpoint ----
        best_ckpt = torch.load(paths["best_model"], map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        model.to(device)
        val_eval_best = evaluate_model(model, val_loader, device)
        preds_df = build_val_predictions_df(val_eval_best, val_dataset, model_name, int(seed),
                                            int(best_ckpt["epoch"]))
        atomic_write_dataframe(preds_df, paths["val_predictions"])

        finished_at = utc_now()
        status_data.update({
            "status": "completed",
            "updated_at_utc": finished_at,
            "finished_at_utc": finished_at,
            "completed_epochs": total_epochs,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "best_val_nll": best_val_nll,
            "best_val_accuracy": best_val_accuracy,
            "first_sustained_degradation_epoch": first_sustained_degradation_epoch,
            "total_time_sec": float(total_time_sec),
            "checkpoint_save_time_sec_total": float(checkpoint_time_sec_total),
            "error": None,
        })
        atomic_write_json(status_data, paths["status"])
        update_experiment_log(experiments_dir, run_id, {
            "model": model_name, "seed": int(seed), "dataset_version": dataset_version,
            "config_hash": cfg["config_hash"], "learning_rate": cfg["learning_rate"],
            "batch_size": cfg["batch_size"], "epochs": total_epochs, "best_epoch": best_epoch,
            "validation_macro_f1": best_val_macro_f1, "validation_accuracy": best_val_accuracy,
            "training_time_sec": total_time_sec, "checkpoint_path": f"runs/{run_id}/best_model.pt",
            "environment": env_string, "hardware": hardware_string, "status": "completed",
            "notes": (f"best checkpoint: epoch {best_epoch}; first_sustained_degradation_epoch="
                      f"{first_sustained_degradation_epoch}"),
        })
        if verbose:
            print(f"[done] {run_id}: best epoch {best_epoch} | best val macro-F1 {best_val_macro_f1:.4f} | "
                  f"val NLL {best_val_nll:.4f} | total time {total_time_sec:.1f}s")
        return {
            "run_id": run_id, "model": model_name, "seed": int(seed), "status": "completed",
            "skipped": False, "best_epoch": best_epoch, "best_val_macro_f1": best_val_macro_f1,
            "best_val_nll": best_val_nll, "best_val_accuracy": best_val_accuracy,
            "total_time_sec": float(total_time_sec),
            "val_predictions_path": str(paths["val_predictions"]),
        }
    except Exception as exc:
        status_data.update({
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "updated_at_utc": utc_now(),
        })
        try:
            atomic_write_json(status_data, paths["status"])
        except Exception:
            pass
        try:
            update_experiment_log(experiments_dir, run_id, {
                "status": "failed", "notes": f"{type(exc).__name__}: {exc}",
                "training_time_sec": total_time_sec,
            })
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# Progress, timing estimate and verification helpers
# ---------------------------------------------------------------------------
def progress_table(experiments_dir: str | Path) -> pd.DataFrame:
    """Status summary for the six expected runs.

    A run directory created with an old configuration (different config hash or
    epoch budget) is reported as 'stale_old_config' and is NOT counted as
    completed; run_training archives it and starts fresh under the current config.
    """
    experiments_dir = Path(experiments_dir)
    rows = []
    for model_name in MODEL_NAMES:
        total_epochs = int(TRAINING_CONFIGS[model_name]["epochs"])
        for seed in SEEDS:
            run_id = f"{model_name}_seed{seed}"
            run_dir = experiments_dir / "runs" / run_id
            base = {
                "run_id": run_id, "model": model_name, "seed": seed,
                "completed_epochs": 0, "total_epochs": total_epochs,
                "best_epoch": None, "best_val_macro_f1": None, "best_val_nll": None,
                "total_time_sec": None, "resume_count": 0, "note": "",
            }
            if run_dir_is_stale(run_dir):
                info = existing_run_config_info(run_dir)
                row = dict(base)
                row.update({
                    "status": "stale_old_config",
                    "note": (f"old config_hash={str(info.get('config_hash'))[:8]}, "
                             f"old epochs={info.get('total_epochs')}; will be archived and restarted"),
                })
                rows.append(row)
                continue
            status = read_json(run_dir / "run_status.json")
            if status is None:
                row = dict(base)
                row["status"] = "not_started"
                rows.append(row)
            else:
                row = dict(base)
                row.update({
                    "status": status.get("status"),
                    "completed_epochs": status.get("completed_epochs"),
                    "total_epochs": total_epochs,
                    "best_epoch": status.get("best_epoch"),
                    "best_val_macro_f1": status.get("best_val_macro_f1"),
                    "best_val_nll": status.get("best_val_nll"),
                    "total_time_sec": status.get("total_time_sec"),
                    "resume_count": status.get("resume_count", 0),
                })
                rows.append(row)
    return pd.DataFrame(rows)


def estimate_remaining_runtime(experiments_dir: str | Path) -> dict[str, Any]:
    """Estimate remaining runtime from *actual measured epochs* (never fabricated).

    For each model, the mean measured epoch_time_sec (train + post-epoch eval)
    plus mean measured checkpoint save time per epoch are multiplied by the
    number of remaining epochs.  Models without any measured epoch are left as
    None with an explicit message.
    """
    experiments_dir = Path(experiments_dir)
    table_rows = []
    for model_name in MODEL_NAMES:
        total_epochs = int(TRAINING_CONFIGS[model_name]["epochs"])
        epoch_times: list[float] = []
        ckpt_per_epoch: list[float] = []
        remaining_epochs = 0
        for seed in SEEDS:
            run_dir = experiments_dir / "runs" / f"{model_name}_seed{seed}"
            if run_dir_is_stale(run_dir):
                # Old-config artifacts will be archived and restarted from epoch 1.
                remaining_epochs += total_epochs
                continue
            hist_path = run_dir / "history.csv"
            if hist_path.exists():
                hist = pd.read_csv(hist_path)
                if "epoch_time_sec" in hist.columns and len(hist):
                    epoch_times.extend(hist["epoch_time_sec"].dropna().astype(float).tolist())
            status = read_json(run_dir / "run_status.json")
            completed = int(status.get("completed_epochs") or 0) if status else 0
            if status and status.get("status") == "completed":
                remaining_epochs += 0
            else:
                remaining_epochs += max(0, total_epochs - completed)
            if status and status.get("checkpoint_save_time_sec_total") and completed > 0:
                ckpt_per_epoch.append(float(status["checkpoint_save_time_sec_total"]) / completed)
        mean_epoch = float(np.mean(epoch_times)) if epoch_times else None
        mean_ckpt = float(np.mean(ckpt_per_epoch)) if ckpt_per_epoch else None
        per_epoch = None
        if mean_epoch is not None:
            per_epoch = mean_epoch + (mean_ckpt if mean_ckpt is not None else 0.0)
        estimated = per_epoch * remaining_epochs if per_epoch is not None else None
        table_rows.append({
            "model": model_name,
            "measured_epochs": len(epoch_times),
            "mean_epoch_time_sec": mean_epoch,
            "mean_checkpoint_time_sec": mean_ckpt,
            "remaining_epochs": int(remaining_epochs),
            "estimated_remaining_sec": estimated,
            "estimated_remaining_min": (estimated / 60.0) if estimated is not None else None,
        })
    table = pd.DataFrame(table_rows)
    total_remaining_epochs = int(table["remaining_epochs"].sum())
    measured_models = table["estimated_remaining_sec"].notna().tolist()
    if total_remaining_epochs == 0:
        message = "All six runs are completed; nothing remains."
    elif not any(measured_models):
        message = ("No timing measurements yet. Run scratchcnn_seed0 and resnet18_seed0 first; "
                   "no runtime estimate is fabricated before measured epochs exist.")
    elif all(measured_models):
        est = float(table["estimated_remaining_sec"].sum())
        message = (f"Approximate remaining time from measured epochs: {est:.0f} s "
                   f"({est / 60.0:.1f} min) for {total_remaining_epochs} remaining epochs. "
                   "Uses mean measured epoch_time_sec + checkpoint overhead per epoch; actual time may vary.")
    else:
        missing = [m for m, ok in zip(table["model"].tolist(), measured_models) if not ok]
        message = (f"Partial timing: no measured epochs yet for {missing}; no estimate is made for "
                   "unmeasured models. See the table for measured models.")
    return {"table": table, "message": message,
            "estimated_remaining_seconds": (float(table["estimated_remaining_sec"].sum())
                                             if all(measured_models) else None)}


def verify_run_outputs(experiments_dir: str | Path, project_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Read-only verification of every completed run directory (validation data only)."""
    experiments_dir = Path(experiments_dir)
    runs_dir = experiments_dir / "runs"
    checks: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return checks

    def add(run_id: str, name: str, passed: bool, detail: str = "") -> None:
        checks.append({"run_id": run_id, "check": name, "passed": bool(passed), "detail": str(detail)})

    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        run_id = run_dir.name
        parsed_model, parsed_seed = parse_run_id(run_id)
        if parsed_model is not None and run_dir_is_stale(run_dir):
            add(run_id, "run uses current approved configuration", False,
                "stale old-configuration artifacts; will be archived and restarted on next training run")
            continue
        status = read_json(run_dir / "run_status.json")
        if not status or status.get("status") != "completed":
            add(run_id, "run completed", False, f"status={status.get('status') if status else 'missing'}")
            continue
        add(run_id, "run status completed", True, f"best_epoch={status.get('best_epoch')}")
        required = ["config.json", "history.csv", "best_model.pt", "last_checkpoint.pt",
                    "val_predictions.csv", "run_status.json"]
        missing = [f for f in required if not (run_dir / f).exists()]
        add(run_id, "all required files exist", len(missing) == 0, f"missing={missing}")

        try:
            model_name, seed_str = run_id.rsplit("_seed", 1)
            seed = int(seed_str)
            valid = model_name in TRAINING_CONFIGS and seed in SEEDS
        except Exception:
            valid = False
        add(run_id, "valid run id", valid, run_id)
        if not valid:
            continue
        cfg_hash = compute_config_hash(model_name)
        config_record = read_json(run_dir / "config.json")
        add(run_id, "config hash matches approved config",
            bool(config_record and config_record.get("config_hash") == cfg_hash
                 and int(config_record.get("seed", -1)) == seed
                 and config_record.get("model") == model_name),
            f"config_hash={cfg_hash[:12]}")

        hist = pd.read_csv(run_dir / "history.csv") if (run_dir / "history.csv").exists() else None
        total_epochs = int(TRAINING_CONFIGS[model_name]["epochs"])
        if hist is not None:
            epochs = hist["epoch"].astype(int).tolist() if "epoch" in hist.columns else []
            add(run_id, "history epochs complete and ordered without duplicates",
                epochs == list(range(1, total_epochs + 1)),
                f"n={len(epochs)}, first={epochs[0] if epochs else None}, last={epochs[-1] if epochs else None}")
            rows = hist.to_dict(orient="records")
            best_row = select_best_row_from_history(rows)
            if best_row is not None:
                add(run_id, "best epoch matches validation rule",
                    int(best_row["epoch"]) == int(status.get("best_epoch") or -1)
                    and abs(float(best_row["val_macro_f1"]) - float(status.get("best_val_macro_f1") or -1)) < 1e-12,
                    f"history_best_epoch={best_row['epoch']}, status_best_epoch={status.get('best_epoch')}")
        else:
            add(run_id, "history csv exists", False, "missing")

        if (run_dir / "best_model.pt").exists():
            best = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
            add(run_id, "best_model metadata matches status",
                best.get("model") == model_name and int(best.get("seed", -1)) == seed
                and int(best.get("epoch", -1)) == int(status.get("best_epoch") or -2)
                and abs(float(best.get("val_macro_f1", -1)) - float(status.get("best_val_macro_f1") or -2)) < 1e-12,
                f"epoch={best.get('epoch')}, val_macro_f1={best.get('val_macro_f1')}")

        if (run_dir / "last_checkpoint.pt").exists():
            last = torch.load(run_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
            add(run_id, "last_checkpoint completed all epochs",
                int(last.get("completed_epoch", -1)) == total_epochs
                and last.get("config_hash") == cfg_hash,
                f"completed_epoch={last.get('completed_epoch')}")

        pred_path = run_dir / "val_predictions.csv"
        if pred_path.exists():
            preds = pd.read_csv(pred_path)
            missing_cols = [c for c in VAL_PREDICTION_COLUMNS if c not in preds.columns]
            detail = f"rows={len(preds)}, missing={missing_cols}"
            ok = len(preds) > 0 and not missing_cols and preds["candidate_id"].is_unique
            if ok:
                ok = bool((preds["y_true"].between(0, NUM_CLASSES - 1)).all()
                          and (preds["y_pred"].between(0, NUM_CLASSES - 1)).all()
                          and (preds["model"] == model_name).all()
                          and (preds["seed"].astype(int) == seed).all()
                          and int(preds["checkpoint_epoch"].iloc[0]) == int(status.get("best_epoch") or -1))
            if ok and project_root is not None:
                val_manifest_path = Path(project_root) / "data" / "manifests" / "val.csv"
                if val_manifest_path.exists():
                    val_ids = set(load_split_manifest(val_manifest_path)["candidate_id"].astype(str))
                    ok = set(preds["candidate_id"].astype(str)) == val_ids
                    detail += f", matches_val_manifest={ok}"
            add(run_id, "validation predictions complete and consistent", ok, detail)
    return checks
