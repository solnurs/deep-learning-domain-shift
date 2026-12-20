"""Frozen experiment protocol constants and artifact verification (Stage 11/12).

Everything here is a frozen identity recorded in ``docs/final_experiment_protocol.md``
and ``docs/model_artifacts.md``.  The phone test set is never referenced or
touched by this module.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.config import CLASSES, CLASS_NAMES

PROTOCOL_ID = "final_experiment_freeze_v1.0_2026-12-21"
PROTOCOL_DOCUMENT = "docs/final_experiment_protocol.md"

# Seed policy: preregistration §9.2 specifies the seed-averaged estimand; the user
# explicitly approved policy A + C1 (seed_averaged_metrics) on 2026-12-21 (Stage 13A).
SEED_POLICY_STATUS = "approved"
SEED_POLICY = "seed_averaged_metrics"
SEED_POLICY_APPROVED_DATE = "2026-12-21"
SEED_POLICY_PROPOSED = SEED_POLICY  # legacy alias
LAST_EPOCH_SENSITIVITY_STATUS = "approved"
SPECIMEN_CLUSTER_SENSITIVITY_STATUS = "approved"
E2_PHONE_EVALUATION_STATUS = "not_approved"
PHONE_TEST_ACCESS_STATUS = "authorized_stage13b_2026-12-21"

SEEDS = (0, 1, 2)
MODEL_ORDER = ("scratchcnn", "resnet18")
RUN_IDS = tuple(f"{m}_seed{s}" for m in MODEL_ORDER for s in SEEDS)
NUM_CLASSES = 10
LABELS = list(range(NUM_CLASSES))

DATASET_VERSION = "train-693c32d1_val-4582ace7"
TRAIN_MANIFEST_PATH = "data/manifests/train.csv"
VAL_MANIFEST_PATH = "data/manifests/val.csv"
SPLIT_INFO_PATH = "data/manifests/split_info.json"
TRAIN_MANIFEST_SHA256 = "693c32d1b4f2571b2b9f891156fa26039aa02db153757eb96a23baf0535f156f"
VAL_MANIFEST_SHA256 = "4582ace7b742e1ca9993c2238e55a54b2332dea0bfb8dd3261329f35918a4a7f"
SPLIT_INFO_SHA256 = "74885f39a9d95f00e1f506d8847b3c549465ebe80adf8f8b3cbb87751e9743dc"
# Frozen phone-test manifest hash recorded with the test-set lock (README / handoff).
# It is only verified in the explicitly authorized phone_final_evaluation mode.
TEST_PHONE_MANIFEST_SHA256 = "3d2f842739f8618985dbc18958fb94cbf703aae20655eb1b10b65ab7a1ab6712"
EXPECTED_VAL_ROWS = 229
EXPECTED_TRAIN_ROWS = 917
EXPECTED_PHONE_ROWS = 200

CONFIG_HASHES = {
    "scratchcnn": "359bd07ba00255f51d685b41ea0c2c8533c9eb2338d790fd136f14d7ad99b177",
    "resnet18": "06750ebadb6c5b6de1291e1faf6a9bfb05364d9091b6c973c729164e9ec2e4c8",
}
EXPECTED_PARAM_COUNTS = {"scratchcnn": 391466, "resnet18": 11181642}
PREPROCESSING_ID = "letterbox224_imagenet_v1"
CLIP_PREPROCESSING_ID = "clip_official_vit_b32_224_v1"

# Frozen checkpoint identities (verified in Stage 9.8, docs/model_artifacts.md).
FROZEN_RUNS: dict[str, dict[str, Any]] = {
    "scratchcnn_seed0": {
        "model": "scratchcnn", "seed": 0, "config_hash": CONFIG_HASHES["scratchcnn"],
        "best_epoch": 5,
        "checkpoints": {
            "best": {
                "path": "experiments/runs/scratchcnn_seed0/best_model.pt",
                "sha256": "9e57d91bb1ae8e2378ab5dda056d1b5a44bb7a113bdb5c762160f5e6f615437b",
                "size_bytes": 1579893, "epoch_key": "epoch", "epoch": 5,
            },
            "last": {
                "path": "experiments/runs/scratchcnn_seed0/last_checkpoint.pt",
                "sha256": "ca7a8dab90bf46b3cc6a1b80427c8c4891e875a62247707907860b5f8341546f",
                "size_bytes": 4745810, "epoch_key": "completed_epoch", "epoch": 5,
            },
        },
    },
    "scratchcnn_seed1": {
        "model": "scratchcnn", "seed": 1, "config_hash": CONFIG_HASHES["scratchcnn"],
        "best_epoch": 5,
        "checkpoints": {
            "best": {
                "path": "experiments/runs/scratchcnn_seed1/best_model.pt",
                "sha256": "38acdb5476bbd072d11b617c7b67e484937d5d2c5099c7116c3cf4a25b9071a9",
                "size_bytes": 1579893, "epoch_key": "epoch", "epoch": 5,
            },
            "last": {
                "path": "experiments/runs/scratchcnn_seed1/last_checkpoint.pt",
                "sha256": "d3b974ae487fae8550870dc32939732c72121332e4e283fba8affbe3b533a0fb",
                "size_bytes": 4745874, "epoch_key": "completed_epoch", "epoch": 5,
            },
        },
    },
    "scratchcnn_seed2": {
        "model": "scratchcnn", "seed": 2, "config_hash": CONFIG_HASHES["scratchcnn"],
        "best_epoch": 5,
        "checkpoints": {
            "best": {
                "path": "experiments/runs/scratchcnn_seed2/best_model.pt",
                "sha256": "9eab11c22c34ac9d63c563180eb10568cb6f5713928b23d1aa514afb86be3f48",
                "size_bytes": 1579893, "epoch_key": "epoch", "epoch": 5,
            },
            "last": {
                "path": "experiments/runs/scratchcnn_seed2/last_checkpoint.pt",
                "sha256": "51eaf208e610165aa3321dce7b5a1b71e6ba38139b524198a7c4537c80f23d84",
                "size_bytes": 4745874, "epoch_key": "completed_epoch", "epoch": 5,
            },
        },
    },
    "resnet18_seed0": {
        "model": "resnet18", "seed": 0, "config_hash": CONFIG_HASHES["resnet18"],
        "best_epoch": 5,
        "checkpoints": {
            "best": {
                "path": "experiments/runs/resnet18_seed0/best_model.pt",
                "sha256": "bcee607893aa925dfa4efcba1e416368dd54d2b0ee936a7d582e3a907263a4d5",
                "size_bytes": 44808075, "epoch_key": "epoch", "epoch": 5,
            },
            "last": {
                "path": "experiments/runs/resnet18_seed0/last_checkpoint.pt",
                "sha256": "8e4d9b7bb64b9479570d632bc6ed7634e1bf1fbceeea9b08c68d7c7430dba38b",
                "size_bytes": 134339413, "epoch_key": "completed_epoch", "epoch": 5,
            },
        },
    },
    "resnet18_seed1": {
        "model": "resnet18", "seed": 1, "config_hash": CONFIG_HASHES["resnet18"],
        "best_epoch": 4,
        "checkpoints": {
            "best": {
                "path": "experiments/runs/resnet18_seed1/best_model.pt",
                "sha256": "3cf4974a6878b594b54565e07fa068d2ada0bf5b184edb5c7a16cbf676c1f480",
                "size_bytes": 44808075, "epoch_key": "epoch", "epoch": 4,
            },
            "last": {
                "path": "experiments/runs/resnet18_seed1/last_checkpoint.pt",
                "sha256": "e2b6d51a97f0c9c7a4dc9c4d9afa619314b2ee6172ce04831933762b80d4a0fd",
                "size_bytes": 134339477, "epoch_key": "completed_epoch", "epoch": 5,
            },
        },
    },
    "resnet18_seed2": {
        "model": "resnet18", "seed": 2, "config_hash": CONFIG_HASHES["resnet18"],
        "best_epoch": 4,
        "checkpoints": {
            "best": {
                "path": "experiments/runs/resnet18_seed2/best_model.pt",
                "sha256": "589722f376a263d6908e868f88647a0f05d7c09f240d6ff73a92f3c2f2f8a623",
                "size_bytes": 44808075, "epoch_key": "epoch", "epoch": 4,
            },
            "last": {
                "path": "experiments/runs/resnet18_seed2/last_checkpoint.pt",
                "sha256": "3d01aabceb9936252a276f5946fd9c156cbea5390eac34835561dd9b89d195f4",
                "size_bytes": 134339477, "epoch_key": "completed_epoch", "epoch": 5,
            },
        },
    },
}

# Verified in Stage 13A (2026-12-21): model state_dict of last_checkpoint.pt is
# identical to best_model.pt for runs whose best epoch equals the last epoch (5).
# For resnet18_seed1/seed2 the best checkpoint is epoch 4 and differs from epoch 5.
LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS: dict[str, bool] = {
    "scratchcnn_seed0": True,
    "scratchcnn_seed1": True,
    "scratchcnn_seed2": True,
    "resnet18_seed0": True,
    "resnet18_seed1": False,
    "resnet18_seed2": False,
}

# Frozen Stage 7 calibration/selective artifacts (hashes after the Stage 8.3
# provenance-only fix).
FROZEN_ARTIFACT_SHA256: dict[str, str] = {
    "experiments/calibration/decisions.json":
        "4740916314dde02050cac5d36527325427e4f759c767e4fa71aacb7027a09b84",
    "experiments/calibration/temperatures.json":
        "ac712ef7bd0e4c845598a84677106efcefc175757f568aba061a3ef9aa0e2e18",
    "experiments/calibration/thresholds.json":
        "2a02f1bcea71dce2be77bcc921d5f36b4c1830059d290af3431d7d33197cb404",
    "experiments/calibration/calibration_metrics.csv":
        "da83ff11f5d1616f9ad40282960ba4429f5fe3cf381c443a5afa12e659000473",
    "experiments/calibration/selective_metrics.csv":
        "b4c70fd99c5e1813ab4c315da68cf14b79ce5d93eb7e438c1515258f39d87a90",
    "experiments/calibration/reliability_data.csv":
        "92d1d87e5b002397e2503f1bac8699e0b4b03f8df7e20eb84a158ccd2ed16bd6",
    "experiments/calibration/audit_report.json":
        "f0b36fdd571cb583681421d79f11e436ce4637d3030a1b7dc1c5c4d1a3647b1a",
    "experiments/clip/config.json":
        "03a10b0db5beca9ac497fdbfd378cd1456ff82a18ffb9274835cbe550a0dd7f4",
    "experiments/clip/val_predictions.csv":
        "446825a532860a2d1ab438271a6aa46c879f5603e30ec1000d4b3063d2ee3228",
    "experiments/clip/metrics.json":
        "ef181c076d5b11715866cdfcc02edded749d8cde82138e6d18152e87a62cd30b",
    "experiments/clip/confusion_matrix.png":
        "2fb1cc5260a2e9a0cd40db805efce93ff065977198858dc35580c3e1028662a1",
    "experiments/clip/run_metadata.json":
        "cb2d1049e9e08f23ecbd68ce6d748c5e925be3fc007b3fc0672373d4f2d596e6",
    "data/manifests/train.csv": TRAIN_MANIFEST_SHA256,
    "data/manifests/val.csv": VAL_MANIFEST_SHA256,
    "data/manifests/split_info.json": SPLIT_INFO_SHA256,
    "docs/hypothesis_preregistration.md":
        "0e908d0f3c36a918b526f5fa9d26c5f1b8be02de688d23aa14f88b582b42255a",
    "docs/clip_exploratory_protocol.md":
        "e2f3cca34e69778b4ba91b9fcdc4adc0ca027d82312e6083f26cf518969a7f54",
    "docs/preregistration_amendment_clip_2026-12-21.md":
        "06032c273a830bd878f184cfdd982540f3802e22ba276dd23aa87cb86fbd15f4",
}

# Frozen E2 (exploratory, outside H1–H4) reference; no new inference is performed
# by the confirmatory evaluation pipeline.
CLIP_FROZEN = {
    "experiment": "E2",
    "status": "exploratory",
    "model_id": "openai/clip-vit-base-patch32",
    "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
    "weight_file": "pytorch_model.bin",
    "weight_sha256": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "weight_size_bytes": 605247071,
    "prompt_list_sha256": "edff5ead5a1499f6d73e273ade5291e2419624cc073fa315a5133c98a89b7778",
    "prompts": [
        "a photo of an apple", "a photo of a banana", "a photo of a bell pepper",
        "a photo of a carrot", "a photo of a cucumber", "a photo of a lemon",
        "a photo of an onion", "a photo of an orange", "a photo of a potato",
        "a photo of a tomato",
    ],
    "logit_scale_raw": 4.605170249938965,
    "preprocessing_id": CLIP_PREPROCESSING_ID,
    "validation_metrics": {
        "accuracy": 0.9475982532751092,
        "macro_precision": 0.9471835007203999,
        "macro_recall": 0.946505540998962,
        "macro_f1": 0.9455631403326585,
        "nll": 0.2038951988496086,
    },
    "models_dir": "experiments/clip",
}

# Pre-registered bootstrap constants (preregistration Section 10).
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 2026
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5
PERCENTILE_METHOD = "linear"

# Pre-registered Stage 7 selective/calibration constants (Section 7).
TARGET_COVERAGE = 0.80
THRESHOLD_PERCENTILE = 20.0
ECE_BINS_PRIMARY = 15
ECE_BINS_SENSITIVITY = (10, 20)


class FrozenArtifactError(RuntimeError):
    """Raised when a frozen protocol artifact is missing or has changed."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_artifacts(project_root: str | Path, extra_paths: dict[str, str] | None = None) -> dict[str, Any]:
    """Verify SHA-256 of every frozen manifest, calibration, CLIP and protocol file."""
    root = Path(project_root)
    expected = dict(FROZEN_ARTIFACT_SHA256)
    if extra_paths:
        expected.update(extra_paths)
    records: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, Any]] = []
    for rel, expected_sha in expected.items():
        path = root / rel
        if not path.is_file():
            mismatches.append({"path": rel, "reason": "missing", "expected": expected_sha})
            records[rel] = {"exists": False, "sha256": None, "matches": False}
            continue
        actual = sha256_file(path)
        ok = actual == expected_sha
        records[rel] = {"exists": True, "sha256": actual, "matches": ok}
        if not ok:
            mismatches.append({"path": rel, "reason": "sha256_mismatch",
                               "expected": expected_sha, "actual": actual})
    return {
        "all_passed": not mismatches,
        "n_checked": len(expected),
        "n_mismatches": len(mismatches),
        "mismatches": mismatches,
        "files": records,
    }


def load_verified_json(project_root: str | Path, rel_path: str) -> dict[str, Any]:
    """Load a frozen JSON artifact after verifying its SHA-256."""
    root = Path(project_root)
    expected = FROZEN_ARTIFACT_SHA256.get(rel_path)
    if expected is None:
        raise FrozenArtifactError(f"{rel_path} is not listed as a frozen artifact")
    path = root / rel_path
    if not path.is_file():
        raise FrozenArtifactError(f"frozen artifact missing: {rel_path}")
    actual = sha256_file(path)
    if actual != expected:
        raise FrozenArtifactError(
            f"frozen artifact hash mismatch for {rel_path}: expected {expected}, got {actual}"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen_decisions(project_root: str | Path) -> dict[str, Any]:
    return load_verified_json(project_root, "experiments/calibration/decisions.json")


def load_frozen_temperatures(project_root: str | Path) -> dict[str, Any]:
    return load_verified_json(project_root, "experiments/calibration/temperatures.json")


def load_frozen_thresholds(project_root: str | Path) -> dict[str, Any]:
    return load_verified_json(project_root, "experiments/calibration/thresholds.json")


def get_frozen_run_params(project_root: str | Path) -> dict[str, dict[str, Any]]:
    """Return frozen T*, tau, secondary tau and config hashes for all six runs."""
    decisions = load_frozen_decisions(project_root)
    thresholds = load_frozen_thresholds(project_root)
    temperatures = load_frozen_temperatures(project_root)
    params: dict[str, dict[str, Any]] = {}
    for run_id in RUN_IDS:
        entry = FROZEN_RUNS[run_id]
        d = decisions["runs"][run_id]
        t = thresholds["runs"][run_id]
        temp = temperatures["runs"][run_id]
        if d.get("model") != entry["model"] or int(d.get("seed", -1)) != entry["seed"]:
            raise FrozenArtifactError(f"decisions.json model/seed mismatch for {run_id}")
        if abs(float(d["temperature"]) - float(temp["temperature"])) > 1e-15:
            raise FrozenArtifactError(f"temperature mismatch between decisions.json and temperatures.json for {run_id}")
        if d.get("config_hash") != entry["config_hash"]:
            raise FrozenArtifactError(f"config hash mismatch in decisions.json for {run_id}")
        params[run_id] = {
            "run_id": run_id,
            "model": entry["model"],
            "seed": entry["seed"],
            "temperature": float(d["temperature"]),
            "threshold_tau": float(d["confidence_threshold_tau"]),
            "secondary_temperature_scaled_tau": float(t["secondary_temperature_scaled_tau"]),
            "config_hash": d["config_hash"],
        }
    return params


def class_mapping() -> dict[int, str]:
    return dict(CLASSES)


__all__ = [
    "CLASSES", "CLASS_NAMES", "PROTOCOL_ID", "PROTOCOL_DOCUMENT", "SEED_POLICY_STATUS",
    "SEED_POLICY", "SEED_POLICY_APPROVED_DATE", "SEED_POLICY_PROPOSED",
    "LAST_EPOCH_SENSITIVITY_STATUS", "SPECIMEN_CLUSTER_SENSITIVITY_STATUS",
    "E2_PHONE_EVALUATION_STATUS", "PHONE_TEST_ACCESS_STATUS",
    "LAST_CHECKPOINT_EQUALS_BEST_WEIGHTS",
    "SEEDS", "MODEL_ORDER", "RUN_IDS", "NUM_CLASSES", "LABELS",
    "DATASET_VERSION", "TRAIN_MANIFEST_PATH", "VAL_MANIFEST_PATH", "SPLIT_INFO_PATH",
    "TRAIN_MANIFEST_SHA256", "VAL_MANIFEST_SHA256", "SPLIT_INFO_SHA256",
    "TEST_PHONE_MANIFEST_SHA256",
    "EXPECTED_VAL_ROWS", "EXPECTED_TRAIN_ROWS", "EXPECTED_PHONE_ROWS",
    "CONFIG_HASHES", "EXPECTED_PARAM_COUNTS", "PREPROCESSING_ID", "CLIP_PREPROCESSING_ID",
    "FROZEN_RUNS", "FROZEN_ARTIFACT_SHA256", "CLIP_FROZEN", "N_BOOTSTRAP", "BOOTSTRAP_SEED",
    "CI_LOW_PERCENTILE", "CI_HIGH_PERCENTILE", "PERCENTILE_METHOD", "TARGET_COVERAGE",
    "THRESHOLD_PERCENTILE", "ECE_BINS_PRIMARY", "ECE_BINS_SENSITIVITY",
    "FrozenArtifactError", "sha256_file", "verify_frozen_artifacts", "load_verified_json",
    "load_frozen_decisions", "load_frozen_temperatures", "load_frozen_thresholds",
    "get_frozen_run_params", "class_mapping",
]
