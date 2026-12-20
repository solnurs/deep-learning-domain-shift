"""Central configuration and environment helpers for the project.

Everything that depends on the machine or on the project layout lives here so
that the same notebooks can run in local Jupyter, Google Colab and Kaggle
without editing any scientific code.
"""
from __future__ import annotations

import os
import platform
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Fixed class mapping: do not rename or reorder.
# ---------------------------------------------------------------------------
CLASSES: dict[int, str] = {
    0: "apple",
    1: "banana",
    2: "bell_pepper",
    3: "carrot",
    4: "cucumber",
    5: "lemon",
    6: "onion",
    7: "orange",
    8: "potato",
    9: "tomato",
}
CLASS_NAMES: list[str] = [CLASSES[i] for i in sorted(CLASSES)]
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in CLASSES.items()}

# Random seeds used for data splitting and model training.
SEEDS: list[int] = [0, 1, 2]
SPLIT_SEED: int = 42


def detect_environment() -> str:
    """Return 'colab', 'kaggle' or 'local'."""
    if "google.colab" in sys.modules:
        return "colab"
    if "kaggle_secrets" in sys.modules or Path("/kaggle").exists():
        return "kaggle"
    return "local"


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root in a way that works in every environment.

    Priority: explicit environment variable -> walking up to the folder that
    contains requirements.txt and src/config.py -> known Colab/Kaggle paths.
    """
    env_root = os.environ.get("DSSC_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "requirements.txt").exists() and (candidate / "src" / "config.py").exists():
            return candidate

    env = detect_environment()
    if env == "colab":
        return Path("/content/deep-learning-domain-shift")
    if env == "kaggle":
        return Path("/kaggle/working/deep-learning-domain-shift")
    return current


ENVIRONMENT: str = detect_environment()
PROJECT_ROOT: Path = find_project_root()
DATA_ROOT: Path = Path(
    os.environ.get("DSSC_DATA_ROOT", str(PROJECT_ROOT / "data"))
).expanduser().resolve()

TEST_PHONE_DIR: Path = PROJECT_ROOT / "data" / "test_phone"
TEST_PHONE_MANIFEST: Path = TEST_PHONE_DIR / "manifest.csv"
TEST_PHONE_SUMS: Path = TEST_PHONE_DIR / "SHA256SUMS"
MANIFESTS_DIR: Path = PROJECT_ROOT / "data" / "manifests"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
PREDICTIONS_DIR: Path = PROJECT_ROOT / "predictions"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
WEIGHTS_DIR: Path = PROJECT_ROOT / "weights"


def get_device():
    """Return the best available torch device: CUDA, then Apple MPS, then CPU."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def environment_report() -> dict:
    """Collect the environment facts recorded with every experiment."""
    import torch

    info: dict = {
        "environment": ENVIRONMENT,
        "project_root": str(PROJECT_ROOT),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(torch.backends.mps.is_available()),
    }
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except Exception:
        info["torchvision"] = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["device_memory_gb"] = round(props.total_memory / 1e9, 2)
    return info
