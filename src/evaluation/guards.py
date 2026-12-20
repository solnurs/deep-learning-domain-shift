"""Dataset-mode and path guards for the guarded evaluation pipeline (Stage 12).

Safety model
------------
- The default dataset mode is ``validation_dry_run``.
- ``phone_final_evaluation`` requires ALL of:
    1. the exact mode value ``phone_final_evaluation``;
    2. the explicit boolean flag ``i_authorize_phone_final_evaluation=True``;
    3. a non-empty user-supplied authorization token in the environment variable
       ``DSSC_PHONE_EVAL_AUTHORIZATION`` (the token value is never stored, logged
       or compared against a literal in source code);
    4. an explicit, supported ``seed_policy`` (approved in Stage 13A:
       ``seed_averaged_metrics``; no default, must be selected explicitly).
- Validation mode rejects any path containing a ``test_phone`` path component
  (lexically, before any filesystem access) and any symlink.
- No implicit fallback exists between validation and phone datasets.

The guards never list or inspect ``data/test_phone/`` to verify themselves; the
checks below are path-level only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping


class GuardError(RuntimeError):
    """Raised when a dataset-mode, path or authorization guard is violated."""


class DatasetMode(str, Enum):
    VALIDATION_DRY_RUN = "validation_dry_run"
    PHONE_FINAL_EVALUATION = "phone_final_evaluation"


DEFAULT_DATASET_MODE = DatasetMode.VALIDATION_DRY_RUN
PHONE_AUTHORIZATION_ENV_VAR = "DSSC_PHONE_EVAL_AUTHORIZATION"
MIN_AUTHORIZATION_LENGTH = 12
# Preregistration §9.2 defines the seed-averaged estimand; the user approved
# policy A + C1 (seed_averaged_metrics) on 2026-12-21 (Stage 13A).
ALLOWED_SEED_POLICIES = ("seed_averaged_metrics",)


@dataclass(frozen=True)
class DatasetRequest:
    mode: DatasetMode
    project_root: Path
    dataset_root: Path
    manifest_path: Path
    image_path_base: Path
    image_id_column: str
    path_column: str

    @property
    def is_phone_final(self) -> bool:
        return self.mode is DatasetMode.PHONE_FINAL_EVALUATION


def parse_dataset_mode(value: str | DatasetMode) -> DatasetMode:
    """Strictly parse a dataset mode; anything else is rejected."""
    if isinstance(value, DatasetMode):
        return value
    if not isinstance(value, str):
        raise GuardError(f"dataset mode must be a string, got {type(value).__name__}")
    try:
        return DatasetMode(value)
    except ValueError as exc:
        allowed = ", ".join(m.value for m in DatasetMode)
        raise GuardError(f"invalid dataset mode {value!r}; allowed modes: {allowed}") from exc


def _abspath(path: str | Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def is_phone_test_path(path: str | Path, project_root: str | Path) -> bool:
    """Lexical check: does ``path`` refer to the phone test directory or anything inside it?

    This function does not touch the filesystem.
    """
    phone_root = _abspath(Path(project_root) / "data" / "test_phone")
    candidate = _abspath(path)
    if any(part.lower() == "test_phone" for part in candidate.parts):
        return True
    try:
        candidate.relative_to(phone_root)
        return True
    except ValueError:
        return False


def assert_validation_path_allowed(path: str | Path, project_root: str | Path) -> Path:
    """Fail closed if a validation-mode path refers to the phone test set."""
    candidate = _abspath(path)
    if is_phone_test_path(candidate, project_root):
        raise GuardError(
            f"validation mode refused a path that refers to the phone test set: {_display(candidate, project_root)}"
        )
    if candidate.is_symlink():
        raise GuardError(f"symlinks are not allowed in validation mode: {_display(candidate, project_root)}")
    # Resolve (only now, for a non-phone lexical path) and re-check the target.
    resolved = candidate.resolve(strict=False)
    if is_phone_test_path(resolved, project_root):
        raise GuardError(
            f"validation mode refused a path resolving into the phone test set: {_display(candidate, project_root)}"
        )
    return candidate


def check_phone_authorization(i_authorize_flag: bool, env: Mapping[str, str] | None = None) -> None:
    """Require explicit opt-in flag AND a user-supplied environment token."""
    if i_authorize_flag is not True:
        raise GuardError(
            "phone_final_evaluation requires the explicit flag --i-authorize-phone-final-evaluation"
        )
    source = os.environ if env is None else env
    token = str(source.get(PHONE_AUTHORIZATION_ENV_VAR, "")).strip()
    if len(token) < MIN_AUTHORIZATION_LENGTH:
        raise GuardError(
            "phone_final_evaluation requires an explicit user-supplied authorization token: "
            f"set the environment variable {PHONE_AUTHORIZATION_ENV_VAR} to a non-empty phrase "
            f"(at least {MIN_AUTHORIZATION_LENGTH} characters). The token is never stored or logged."
        )


def resolve_dataset_request(
    project_root: str | Path,
    mode: str | DatasetMode = DEFAULT_DATASET_MODE,
    *,
    i_authorize_phone_final_evaluation: bool = False,
    seed_policy: str | None = None,
    env: Mapping[str, str] | None = None,
) -> DatasetRequest:
    """Resolve the dataset request for the selected mode (fail-closed)."""
    parsed = parse_dataset_mode(mode)
    root = _abspath(project_root)
    if parsed is DatasetMode.VALIDATION_DRY_RUN:
        dataset_root = root / "data"
        manifest = dataset_root / "manifests" / "val.csv"
        assert_validation_path_allowed(dataset_root, root)
        assert_validation_path_allowed(manifest, root)
        if not manifest.is_file():
            raise GuardError("validation manifest is missing: data/manifests/val.csv")
        return DatasetRequest(
            mode=parsed,
            project_root=root,
            dataset_root=dataset_root,
            manifest_path=manifest,
            image_path_base=root,
            image_id_column="candidate_id",
            path_column="view_path",
        )

    # Phone final evaluation: explicit authorization + explicit seed policy.
    check_phone_authorization(i_authorize_phone_final_evaluation, env=env)
    if seed_policy is None:
        raise GuardError(
            "phone_final_evaluation requires an explicit --seed-policy "
            "(approved policy: seed_averaged_metrics; no default is applied automatically)"
        )
    if seed_policy not in ALLOWED_SEED_POLICIES:
        raise GuardError(
            f"unsupported seed policy {seed_policy!r}; allowed: {', '.join(ALLOWED_SEED_POLICIES)}"
        )
    dataset_root = root / "data" / "test_phone"
    manifest = dataset_root / "manifest.csv"
    return DatasetRequest(
        mode=parsed,
        project_root=root,
        dataset_root=dataset_root,
        manifest_path=manifest,
        image_path_base=dataset_root,
        image_id_column="image_id",
        path_column="filename",
    )


def validate_phone_image_path(path: str | Path, request: DatasetRequest) -> Path:
    """In authorized phone mode, require every image path to stay inside the phone root."""
    if not request.is_phone_final:
        raise GuardError("validate_phone_image_path called in non-phone mode")
    candidate = _abspath(path)
    try:
        candidate.relative_to(request.dataset_root)
    except ValueError as exc:
        raise GuardError("phone image path escapes the dataset root") from exc
    return candidate


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _display(path: Path, project_root: str | Path) -> str:
    root = _abspath(project_root)
    try:
        return str(path.relative_to(root)) or "."
    except ValueError:
        return path.name


def describe_dataset_request(request: DatasetRequest) -> dict[str, Any]:
    """Safe, log-friendly description of the selected dataset (no absolute paths)."""
    root = request.project_root
    return {
        "mode": request.mode.value,
        "dataset_root": _display(request.dataset_root, root),
        "manifest_path": _display(request.manifest_path, root),
        "image_id_column": request.image_id_column,
        "path_column": request.path_column,
        "phone_test_accessed": request.mode is DatasetMode.PHONE_FINAL_EVALUATION,
    }


def resolve_output_dirs(
    project_root: str | Path,
    mode: str | DatasetMode,
    predictions_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Resolve and guard output directories for the selected mode.

    - validation_dry_run: defaults to ``results/dry_run_validation`` (+ ``predictions``
      subdirectory); must never point into the repository ``predictions/`` or a
      ``phone_final`` path.
    - phone_final_evaluation: defaults to repository ``predictions/`` and
      ``results/final_phone_evaluation``; must never point into a dry-run directory
      or into the phone test set.
    """
    parsed = parse_dataset_mode(mode)
    root = _abspath(project_root)
    if parsed is DatasetMode.VALIDATION_DRY_RUN:
        results = _abspath(results_dir) if results_dir else root / "results" / "dry_run_validation"
        predictions = _abspath(predictions_dir) if predictions_dir else results / "predictions"
        repo_predictions = root / "predictions"
        if _is_within(predictions, repo_predictions) or _is_within(results, repo_predictions):
            raise GuardError("validation_dry_run must not write into the repository predictions/ directory")
        for path in (predictions, results):
            if "phone_final" in str(path).lower():
                raise GuardError("validation_dry_run output path must not contain 'phone_final'")
            if is_phone_test_path(path, root):
                raise GuardError("validation_dry_run output path must not refer to the phone test set")
        return {"predictions_dir": predictions, "results_dir": results}

    predictions = _abspath(predictions_dir) if predictions_dir else root / "predictions"
    results = _abspath(results_dir) if results_dir else root / "results" / "final_phone_evaluation"
    dry_run_root = root / "results" / "dry_run_validation"
    for path in (predictions, results):
        if is_phone_test_path(path, root):
            raise GuardError("phone_final_evaluation output path must not be inside the phone test set")
        if _is_within(path, dry_run_root):
            raise GuardError("phone_final_evaluation must not write into the validation dry-run directory")
    return {"predictions_dir": predictions, "results_dir": results}


def prepare_output_dir(path: str | Path, project_root: str | Path) -> Path:
    """Create an output directory; refuse to reuse a non-empty directory (no overwrite)."""
    target = _abspath(path)
    if is_phone_test_path(target, project_root):
        raise GuardError("output directory must not refer to the phone test set")
    if target.exists():
        if not target.is_dir():
            raise GuardError(f"output path exists and is not a directory: {_display(target, project_root)}")
        if any(target.iterdir()):
            raise GuardError(
                f"output directory already exists and is not empty (refusing to overwrite): "
                f"{_display(target, project_root)}"
            )
    else:
        target.mkdir(parents=True, exist_ok=True)
    return target


__all__ = [
    "GuardError", "DatasetMode", "DEFAULT_DATASET_MODE", "PHONE_AUTHORIZATION_ENV_VAR",
    "MIN_AUTHORIZATION_LENGTH", "ALLOWED_SEED_POLICIES", "DatasetRequest",
    "parse_dataset_mode", "is_phone_test_path", "assert_validation_path_allowed",
    "check_phone_authorization", "resolve_dataset_request", "validate_phone_image_path",
    "describe_dataset_request", "resolve_output_dirs", "prepare_output_dir",
]
