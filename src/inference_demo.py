#!/usr/bin/env python3
"""One-command inference demo for the frozen E1 ResNet-18 model (DSSC5113 Final Project).

Runs a verified E1 ResNet-18 best checkpoint on ONE new image path using the
exact frozen evaluation preprocessing (letterbox224_imagenet_v1), prints the
predicted class, confidence, top-k probabilities and the frozen selective
threshold decision.  It does not load phone-test images and does not modify
checkpoints or any project artifact.

Example (run from the repository root):
    python3 -m src.inference_demo --image demo/synthetic_demo_input.png

The E1 checkpoint must exist locally at
``experiments/runs/<run_id>/best_model.pt`` (for example resnet18_seed0).
It is not stored in Git; download it from the GitHub Release
``final-model-weights`` (see docs/model_artifacts.md and README.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import softmax  # noqa: E402
from src.evaluation import inference, model_loader, protocol  # noqa: E402

ALLOWED_RUN_IDS = ("resnet18_seed0", "resnet18_seed1", "resnet18_seed2")


class DemoError(RuntimeError):
    """Raised for invalid demo inputs (bad path, phone-test path, wrong run id)."""


def ensure_allowed_image_path(image_path: str | Path, project_root: Path = ROOT) -> Path:
    """Reject phone-test paths and missing/non-file inputs; return resolved path."""
    p = Path(image_path).expanduser()
    if any(part.lower() == "test_phone" for part in p.parts):
        raise DemoError("Refusing a path containing 'test_phone': the demo must not use the frozen phone test set.")
    try:
        resolved = p.resolve(strict=True)
    except FileNotFoundError as exc:
        raise DemoError(f"Input image not found: {p}") from exc
    phone_root = (project_root / "data" / "test_phone").resolve(strict=False)
    try:
        resolved.relative_to(phone_root)
        raise DemoError("Refusing an image inside data/test_phone: use a new input image, not the frozen phone test set.")
    except ValueError:
        pass
    if not resolved.is_file():
        raise DemoError(f"Input path is not a file: {resolved}")
    return resolved


def load_demo_model(run_id: str = "resnet18_seed0", device: str = "cpu",
                    project_root: Path = ROOT):
    """Load + verify one E1 ResNet-18 best checkpoint and its frozen calibration params."""
    if run_id not in ALLOWED_RUN_IDS:
        raise DemoError(f"run_id must be one of {ALLOWED_RUN_IDS}, got {run_id!r}")
    params = protocol.get_frozen_run_params(project_root).get(run_id)
    if params is None:
        raise DemoError(f"Frozen calibration parameters are unavailable for {run_id}")
    try:
        loaded = model_loader.load_e0_e1_model(project_root, run_id, checkpoint_kind="best", device=device)
    except model_loader.ModelVerificationError as exc:
        raise DemoError(
            f"Could not verify/load the frozen checkpoint for {run_id}: {exc}. "
            "Download the six approved best checkpoints from the GitHub Release 'final-model-weights' into "
            "experiments/runs/<run_id>/best_model.pt (see docs/model_artifacts.md)."
        ) from exc
    return loaded, params


def predict_one(model, image_path: str | Path, *, device: str = "cpu",
                top_k: int = 5, project_root: Path = ROOT) -> dict[str, Any]:
    """Apply the exact frozen evaluation preprocessing and return prediction details."""
    if int(top_k) < 1 or int(top_k) > protocol.NUM_CLASSES:
        raise DemoError(f"top_k must be between 1 and {protocol.NUM_CLASSES}")
    safe_path = ensure_allowed_image_path(image_path, project_root)
    try:
        with Image.open(safe_path) as img:
            rgb = img.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise DemoError(f"Could not decode input image: {exc}") from exc

    transform = inference.build_eval_transform_for_protocol(protocol.PREPROCESSING_ID)
    tensor = transform(rgb).unsqueeze(0).to(device).float()

    import torch

    model.eval()
    with torch.inference_mode():
        logits_t = model(tensor)
    logits = logits_t.detach().float().cpu().numpy().astype(np.float64)
    if logits.shape != (1, protocol.NUM_CLASSES) or not np.all(np.isfinite(logits)):
        raise DemoError(f"Unexpected/non-finite logits shape: {logits.shape}")
    probs = softmax(logits)[0]
    predicted_id = int(np.argmax(probs))
    order = np.argsort(-probs, kind="stable")
    top = [
        {"class_id": int(i), "class_name": protocol.CLASS_NAMES[int(i)], "probability": float(probs[int(i)])}
        for i in order[: int(top_k)]
    ]
    try:
        display_path = str(safe_path.relative_to(project_root.resolve()))
    except ValueError:
        display_path = safe_path.name
    return {
        "image_path": display_path,
        "image_name": safe_path.name,
        "image_size": [int(rgb.width), int(rgb.height)],
        "preprocessing_id": protocol.PREPROCESSING_ID,
        "logits": logits[0].tolist(),
        "probabilities": probs.tolist(),
        "predicted_class_id": predicted_id,
        "predicted_class_name": protocol.CLASS_NAMES[predicted_id],
        "confidence": float(probs[predicted_id]),
        "top_k": top,
    }


def run_demo(image_path: str | Path, run_id: str = "resnet18_seed0", device: str = "cpu",
             top_k: int = 5, project_root: Path = ROOT) -> dict[str, Any]:
    """Load a verified E1 checkpoint, predict one new image and apply frozen selective threshold."""
    loaded, params = load_demo_model(run_id, device=device, project_root=project_root)
    result = predict_one(loaded.model, image_path, device=device, top_k=top_k, project_root=project_root)
    tau = float(params["threshold_tau"])
    accepted = bool(result["confidence"] >= tau)
    result.update({
        "run_id": run_id,
        "model_name": loaded.model_name,
        "seed": loaded.seed,
        "checkpoint_path": loaded.checkpoint_path,
        "checkpoint_sha256": loaded.checkpoint_sha256,
        "checkpoint_epoch": loaded.checkpoint_epoch,
        "checkpoint_load_mode": loaded.load_mode,
        "n_parameters": loaded.n_parameters,
        "frozen_temperature": float(params["temperature"]),
        "frozen_threshold_tau": tau,
        "selective_threshold_accepted": accepted,
        "confidence_warning": (
            "Confidence is an uncalibrated softmax maximum and is NOT a guarantee of correctness. "
            "On the frozen phone test set, E1 ResNet-18 made high-confidence errors (confidence >= 0.90) "
            "and its frozen selective threshold accepted only about 35.3% of phone photos versus the 80% "
            "validation target. Use this demo only as a model inspection tool, not as a safety guarantee."
        ),
    })
    return result


def format_result(result: dict[str, Any]) -> str:
    lines = [
        "E1 ResNet-18 inference demo (single new input image; no phone-test data)",
        f"Input image: {result['image_path']} ({result['image_size'][0]}x{result['image_size'][1]} RGB)",
        f"Model: {result['run_id']} ({result['model_name']}, seed {result['seed']})",
        f"Checkpoint: {result['checkpoint_path']} (SHA-256 {result['checkpoint_sha256'][:16]}..., epoch {result['checkpoint_epoch']})",
        f"Preprocessing: {result['preprocessing_id']} (exact frozen evaluation transform)",
        f"Predicted class: {result['predicted_class_id']} = {result['predicted_class_name']}",
        f"Confidence (uncalibrated max-softmax): {result['confidence']:.4f}",
        f"Frozen selective threshold tau (validation 80% target): {result['frozen_threshold_tau']:.4f}",
        f"Accepted by frozen threshold: {result['selective_threshold_accepted']}",
        f"Frozen calibration temperature T*: {result['frozen_temperature']:.4f} (does not change argmax)",
        "Top predictions:",
    ]
    for rank, item in enumerate(result["top_k"], 1):
        lines.append(f"  {rank}. {item['class_id']:>2}  {item['class_name']:<12} {item['probability']:.4f}")
    lines.append("NOTE: " + result["confidence_warning"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-image inference demo for the verified frozen E1 ResNet-18 checkpoint."
    )
    parser.add_argument("--image", required=True, help="Path to a NEW image (must not be in data/test_phone).")
    parser.add_argument("--run-id", default="resnet18_seed0", choices=ALLOWED_RUN_IDS,
                        help="Frozen E1 ResNet-18 run (default: resnet18_seed0).")
    parser.add_argument("--device", default="cpu", help="torch device (default: cpu).")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions to display (default: 5).")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of text.")
    args = parser.parse_args(argv)
    try:
        result = run_demo(args.image, run_id=args.run_id, device=args.device, top_k=args.top_k)
    except DemoError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
