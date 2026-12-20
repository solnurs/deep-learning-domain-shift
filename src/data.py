"""Data loading, group-aware splitting, integrity checks and image transforms.

Used by ``notebooks/02_Preprocessing_and_Splitting.ipynb`` and, later, by the
training notebooks.  Stage 3 scope only: no model architectures, training
loops or evaluation code live here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fftpack import dct
from scipy.stats import chi2
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLASS_NAMES, CLASS_TO_ID, SPLIT_SEED

# ---------------------------------------------------------------------------
# Frozen preprocessing parameters (Stage 3). Do not change without approval.
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
N_SPLITS = 5
NEAR_DUP_PHASH_THRESHOLD = 8

# Columns that must exist and be complete in the training manifest.
CRITICAL_COLUMNS = [
    "candidate_id", "class_name", "source", "group_id", "view_path",
    "title", "license", "attribution", "source_page_url", "sha256_original",
]

# Column order of the saved split manifests: every original manifest column
# is preserved, plus fields derived/verified in notebook 02.
SPLIT_COLUMNS = [
    "candidate_id", "class_id", "class_name", "source", "group_id", "split",
    "image_path", "view_path", "local_path", "title", "author", "license",
    "license_url", "attribution", "source_page_url", "original_url_used",
    "original_width", "original_height", "original_format", "sha256_original",
    "sha256_view", "crop_x0", "crop_y0", "crop_x1", "crop_y1",
    "crop_width", "crop_height", "phash_view", "phash_recomputed",
    "final_status",
]


def _check(name: str, passed: bool, detail: str = "") -> dict:
    """Build one {check, passed, detail} record for the PASS/FAIL tables."""
    return {"check": name, "passed": bool(passed), "detail": str(detail)}


# ---------------------------------------------------------------------------
# Manifest loading and inspection
# ---------------------------------------------------------------------------
def resolve_path(path: str | Path, project_root: str | Path) -> Path:
    """Resolve a manifest path (stored relative to the repository root)."""
    p = Path(path)
    return p if p.is_absolute() else Path(project_root) / p


def load_training_manifest(path: str | Path) -> pd.DataFrame:
    """Read the final training manifest; keep ID and hash columns as strings."""
    return pd.read_csv(
        path,
        dtype={"candidate_id": str, "group_id": str, "phash_view": str},
    )


def manifest_checks(df: pd.DataFrame, project_root: str | Path, expected_rows: int = 1146) -> list[dict]:
    """Structural checks of the training manifest (Task 3.1)."""
    checks = []
    checks.append(_check("row count == 1146", len(df) == expected_rows, f"rows={len(df)}"))
    checks.append(_check("candidate_id unique", df["candidate_id"].is_unique,
                         f"unique={df['candidate_id'].nunique()}"))
    checks.append(_check("all final_status ACCEPTED", (df["final_status"] == "ACCEPTED").all(),
                         df["final_status"].value_counts().to_dict()))
    checks.append(_check("class set matches config.py", set(df["class_name"]) == set(CLASS_NAMES),
                         sorted(df["class_name"].unique())))
    checks.append(_check("source values", set(df["source"]) == {"openimages", "wikimedia_commons"},
                         sorted(df["source"].unique())))

    missing_cols = [c for c in CRITICAL_COLUMNS if c not in df.columns]
    checks.append(_check("critical columns present", not missing_cols, missing_cols or "all present"))
    if not missing_cols:
        null_counts = {c: int(df[c].isna().sum()) for c in CRITICAL_COLUMNS if df[c].isna().any()}
        checks.append(_check("critical columns complete", not null_counts, null_counts or "no missing values"))

    checks.append(_check("group_id non-empty", (df["group_id"].astype(str).str.len() > 0).all(),
                         f"unique groups={df['group_id'].nunique()}"))
    missing_files = [p for p in df["view_path"]
                     if not resolve_path(p, project_root).exists()]
    checks.append(_check("all view_path files exist", len(missing_files) == 0,
                         f"missing={len(missing_files)}"))
    return checks


# ---------------------------------------------------------------------------
# Hashing helpers (SHA-256 and 64-bit perceptual hash)
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phash64(path: str | Path) -> int:
    """64-bit perceptual hash: 8x8 low-frequency DCT of a 32x32 grayscale image.

    Same algorithm as the Step 2 / Step 1c duplicate audit and notebook 01:
    32x32 grayscale (LANCZOS) -> orthonormal 2-D DCT -> top-left 8x8 ->
    threshold each coefficient against the median of the 63 AC coefficients.
    """
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
                          dtype=np.float64)
    coeff = dct(dct(gray, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    median = np.median(coeff[1:])
    bits = (coeff > median).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def pairwise_hamming(a, b) -> np.ndarray:
    """Hamming distances between two uint64 pHash arrays (rows of a vs rows of b)."""
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    return np.bitwise_count(a[:, None] ^ b[None, :])


def hash_view_images(df: pd.DataFrame, project_root: str | Path) -> pd.DataFrame:
    """Compute SHA-256 and 64-bit pHash for every view image.

    Returns a DataFrame indexed by candidate_id with columns sha256_view, phash.
    """
    rows = {}
    for row in df.itertuples(index=False):
        path = resolve_path(row.view_path, project_root)
        rows[row.candidate_id] = {"sha256_view": sha256_file(path), "phash": phash64(path)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "candidate_id"
    return out


def compute_test_hashes(test_manifest_path: str | Path, test_dir: str | Path) -> pd.DataFrame:
    """pHash of every frozen phone-test image (read-only)."""
    tm = pd.read_csv(test_manifest_path)
    rows = []
    for r in tm.itertuples(index=False):
        rows.append({
            "image_id": r.image_id,
            "sanitized_sha256": r.sanitized_sha256,
            "phash": phash64(Path(test_dir) / r.filename),
        })
    return pd.DataFrame(rows)


def verify_sha256sums(directory: str | Path) -> dict:
    """Verify a ``shasum -a 256``-style SHA256SUMS file inside ``directory``."""
    directory = Path(directory)
    ok = bad = 0
    bad_files = []
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        path = directory / rel
        if path.exists() and sha256_file(path) == digest:
            ok += 1
        else:
            bad += 1
            bad_files.append(rel)
    return {"ok": ok, "bad": bad, "bad_files": bad_files}


# ---------------------------------------------------------------------------
# Group-aware train/validation split
# ---------------------------------------------------------------------------
def make_folds(df: pd.DataFrame, n_splits: int = N_SPLITS, random_state: int = SPLIT_SEED,
               target_col: str = "class_name", group_col: str = "group_id") -> np.ndarray:
    """Assign each image to one of ``n_splits`` folds with StratifiedGroupKFold.

    Groups (``group_id``) are never split; stratification approximates the
    ``class_name`` distribution of every fold.  Returns an integer array of
    fold labels (0..n_splits-1) aligned with the rows of ``df``.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = np.full(len(df), -1, dtype=int)
    for k, (_, val_idx) in enumerate(
        splitter.split(np.zeros(len(df)), df[target_col].values, df[group_col].values)
    ):
        folds[val_idx] = k
    assert (folds >= 0).all(), "every image must receive a fold label"
    return folds


def fold_balance_table(df: pd.DataFrame, fold_ids: np.ndarray, n_splits: int = N_SPLITS) -> pd.DataFrame:
    """Describe each candidate fold (used as validation) in terms of class and source balance.

    All statistics compare a fold's validation counts with the expected
    fraction ``1 / n_splits`` of each full-pool cell:

    - ``chi2_class``: sum((val - expected)^2 / expected) over the 10 classes.
    - ``p_class``: chi-square survival probability (descriptive only: groups
      make the images slightly dependent, so this is not a formal test).
    - ``chi2_class_source``: the same statistic over all class x source cells.
    - ``max_source_share_dev_pp``: largest absolute difference, in percentage
      points, between a validation class's source share and its full-pool
      source share, over the five classes containing both sources.
    """
    frac = 1.0 / n_splits
    full_class = df.groupby("class_name").size()
    full_cs = df.groupby(["class_name", "source"]).size()
    rows = []
    for k in range(n_splits):
        val = df[fold_ids == k]
        vc = val.groupby("class_name").size().reindex(full_class.index, fill_value=0)
        vcs = val.groupby(["class_name", "source"]).size().reindex(full_cs.index, fill_value=0)
        exp_c = full_class * frac
        exp_cs = full_cs * frac
        chi2_class = float((((vc - exp_c) ** 2) / exp_c).sum())
        chi2_cs = float((((vcs - exp_cs) ** 2) / exp_cs).sum())

        max_pp = 0.0
        for cls in full_class.index:
            cell = full_cs.loc[cls]
            if (cell > 0).sum() > 1:  # mixed-source class only
                full_share = cell / cell.sum()
                val_cell = vcs.loc[cls]
                val_share = val_cell / val_cell.sum()
                max_pp = max(max_pp, float((val_share - full_share).abs().max() * 100))

        rows.append({
            "fold": k,
            "val_n": int(len(val)),
            "val_pct": round(100.0 * len(val) / len(df), 2),
            "classes_in_val": int(val["class_name"].nunique()),
            "min_class_val": int(vc.min()),
            "chi2_class": round(chi2_class, 2),
            "p_class": float(chi2.sf(chi2_class, df=len(full_class) - 1)),
            "chi2_class_source": round(chi2_cs, 2),
            "max_source_share_dev_pp": round(max_pp, 1),
        })
    return pd.DataFrame(rows)


def select_validation_fold(balance: pd.DataFrame, n_splits: int = N_SPLITS,
                           fraction_tolerance_pp: float = 2.0,
                           min_class_val: int = 15, alpha: float = 0.05) -> tuple[int, list[int]]:
    """Apply the Stage 3 fold-selection rule and return (selected_fold, eligible_folds).

    A fold is eligible if: all 10 classes appear in validation; the validation
    size is within +/- ``fraction_tolerance_pp`` of 100/n_splits percent; the
    class-count chi-square p-value exceeds ``alpha`` (no significant class
    imbalance); and every class has at least ``min_class_val`` validation
    images.  Among eligible folds, the one with the smallest
    ``max_source_share_dev_pp`` is selected (ties -> lowest fold index).
    """
    target_pct = 100.0 / n_splits
    eligible = balance[
        (balance["classes_in_val"] == len(CLASS_NAMES))
        & ((balance["val_pct"] - target_pct).abs() <= fraction_tolerance_pp)
        & (balance["p_class"] > alpha)
        & (balance["min_class_val"] >= min_class_val)
    ]
    if eligible.empty:
        raise ValueError("no fold satisfies the selection criteria; inspect the balance table")
    best = eligible.sort_values(["max_source_share_dev_pp", "fold"]).iloc[0]
    return int(best["fold"]), eligible["fold"].astype(int).tolist()


def build_split(df: pd.DataFrame, fold_ids: np.ndarray, val_fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, val_df) with class_id, split and image_path columns added."""
    out = df.copy()
    out["class_id"] = out["class_name"].map(CLASS_TO_ID).astype(int)
    out["image_path"] = out["view_path"]
    out["split"] = np.where(fold_ids == val_fold, "validation", "train")
    train = out[out["split"] == "train"].reset_index(drop=True)
    val = out[out["split"] == "validation"].reset_index(drop=True)
    return train, val


# ---------------------------------------------------------------------------
# Split integrity checks
# ---------------------------------------------------------------------------
def split_integrity_checks(train: pd.DataFrame, val: pd.DataFrame, full: pd.DataFrame,
                           hashes: pd.DataFrame, project_root: str | Path,
                           threshold: int = NEAR_DUP_PHASH_THRESHOLD) -> list[dict]:
    """Programmatic checks A-D of Task 3.3 (IDs, groups, files, exact/near duplicates).

    ``hashes`` is the table returned by :func:`hash_view_images` (indexed by
    candidate_id, with columns ``sha256_view`` and ``phash``).
    """
    checks = []
    train_ids, val_ids = set(train["candidate_id"]), set(val["candidate_id"])
    full_ids = set(full["candidate_id"])

    # A. candidate IDs
    checks.append(_check("no duplicate candidate_id in train", train["candidate_id"].is_unique,
                         f"n={len(train)}, unique={train['candidate_id'].nunique()}"))
    checks.append(_check("no duplicate candidate_id in validation", val["candidate_id"].is_unique,
                         f"n={len(val)}, unique={val['candidate_id'].nunique()}"))
    checks.append(_check("zero candidate_id overlap between splits", len(train_ids & val_ids) == 0,
                         f"overlap={len(train_ids & val_ids)}"))
    checks.append(_check("train + validation == full manifest", len(train) + len(val) == len(full),
                         f"{len(train)} + {len(val)} = {len(train) + len(val)} (manifest {len(full)})"))
    checks.append(_check("train + validation cover manifest exactly (no missing/extra)",
                         (train_ids | val_ids) == full_ids,
                         f"missing={len(full_ids - (train_ids | val_ids))}, "
                         f"extra={len((train_ids | val_ids) - full_ids)}"))

    # B. groups
    train_groups, val_groups = set(train["group_id"]), set(val["group_id"])
    checks.append(_check("zero group_id overlap between splits", len(train_groups & val_groups) == 0,
                         f"overlap={len(train_groups & val_groups)}"))
    multi_groups = full.groupby("group_id")["candidate_id"].apply(list)
    multi_groups = multi_groups[multi_groups.str.len() > 1]
    kept_together = all(set(m) <= train_ids or set(m) <= val_ids for m in multi_groups)
    checks.append(_check("all multi-image groups kept in a single split", kept_together,
                         f"multi-image groups={len(multi_groups)}"))

    # C. files and exact hashes
    all_paths = list(train["image_path"]) + list(val["image_path"])
    missing_paths = [p for p in all_paths if not resolve_path(p, project_root).exists()]
    checks.append(_check("all image paths exist", len(missing_paths) == 0,
                         f"missing={len(missing_paths)}"))
    path_overlap = set(train["image_path"]) & set(val["image_path"])
    checks.append(_check("no image path in both splits", len(path_overlap) == 0,
                         f"overlap={len(path_overlap)}"))
    checks.append(_check("SHA-256 and pHash computed for every image", full_ids <= set(hashes.index),
                         f"hashed={len(hashes)}"))

    tr_sha = train["candidate_id"].map(hashes["sha256_view"])
    va_sha = val["candidate_id"].map(hashes["sha256_view"])
    checks.append(_check("no duplicate SHA-256 inside train", bool(tr_sha.is_unique),
                         f"duplicate rows={int(tr_sha.duplicated().sum())}"))
    checks.append(_check("no duplicate SHA-256 inside validation", bool(va_sha.is_unique),
                         f"duplicate rows={int(va_sha.duplicated().sum())}"))
    cross_sha = set(tr_sha) & set(va_sha)
    checks.append(_check("no exact SHA-256 duplicate across splits", len(cross_sha) == 0,
                         f"matches={len(cross_sha)}"))
    pool_dupes = int(hashes["sha256_view"].duplicated().sum())
    checks.append(_check("no exact SHA-256 duplicate in full training pool", pool_dupes == 0,
                         f"duplicate rows={pool_dupes}"))

    # D. near-duplicates across splits (pHash recomputed from the view files)
    tr_ph = train["candidate_id"].map(hashes["phash"]).to_numpy(dtype=np.uint64)
    va_ph = val["candidate_id"].map(hashes["phash"]).to_numpy(dtype=np.uint64)
    dist = pairwise_hamming(tr_ph, va_ph)
    n_le = int((dist <= threshold).sum())
    n_mid = int(((dist > threshold) & (dist <= 14)).sum())
    checks.append(_check(f"zero cross-split pHash pairs <= {threshold}", n_le == 0,
                         f"pairs<= {threshold}: {n_le}; min distance={int(dist.min())}; "
                         f"pairs at 9-14 (manually reviewed in dataset audit)={n_mid}"))
    return checks


def test_set_checks(train: pd.DataFrame, val: pd.DataFrame, hashes: pd.DataFrame,
                    test_hashes: pd.DataFrame, test_manifest: pd.DataFrame,
                    threshold: int = NEAR_DUP_PHASH_THRESHOLD) -> list[dict]:
    """Checks E of Task 3.3: the training split is disjoint from the frozen test set."""
    checks = []
    tv = pd.concat([train, val], ignore_index=True)
    id_overlap = set(tv["candidate_id"]) & set(test_manifest["image_id"])
    checks.append(_check("no test image_id in train/validation", len(id_overlap) == 0,
                         f"overlap={len(id_overlap)}"))
    in_test_dir = [p for p in tv["image_path"] if Path(p).parts[:2] == ("data", "test_phone")]
    checks.append(_check("no train/validation path inside data/test_phone", len(in_test_dir) == 0,
                         f"paths={len(in_test_dir)}"))
    tv_sha = tv["candidate_id"].map(hashes["sha256_view"])
    sha_match = set(tv_sha) & set(test_hashes["sanitized_sha256"])
    checks.append(_check("no exact SHA-256 match with test images", len(sha_match) == 0,
                         f"matches={len(sha_match)}"))
    tv_ph = tv["candidate_id"].map(hashes["phash"]).to_numpy(dtype=np.uint64)
    te_ph = test_hashes["phash"].to_numpy(dtype=np.uint64)
    dist = pairwise_hamming(tv_ph, te_ph)
    n_le = int((dist <= threshold).sum())
    checks.append(_check(f"zero pHash pairs <= {threshold} with test set", n_le == 0,
                         f"pairs<= {threshold}: {n_le}; min distance={int(dist.min())}"))
    return checks


# ---------------------------------------------------------------------------
# Deterministic preprocessing and training augmentation
# ---------------------------------------------------------------------------
class LetterboxResize:
    """Aspect-preserving resize so the longer side is ``size``, then center-pad to size x size.

    No image content is cropped: the whole photograph is kept, the original
    aspect ratio is preserved, and the remaining border is filled with a
    constant value (black, 0).  The transform always returns an RGB image.
    """

    def __init__(self, size: int = IMAGE_SIZE, fill: int = 0):
        self.size = int(size)
        self.fill = int(fill)

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        w, h = img.size
        scale = self.size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.size, self.size), (self.fill,) * 3)
        canvas.paste(resized, ((self.size - new_w) // 2, (self.size - new_h) // 2))
        return canvas


def build_eval_transform():
    """Deterministic validation/test preprocessing: letterbox -> ToTensor -> ImageNet normalize."""
    from torchvision import transforms

    return transforms.Compose([
        LetterboxResize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_train_transform():
    """Conservative training augmentation on top of the same deterministic preprocessing.

    Order: letterbox first (bounds the cost of the random ops to 224x224 and
    gives a square canvas), then geometric and photometric augmentation.
    """
    from torchvision import transforms

    return transforms.Compose([
        LetterboxResize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15, interpolation=transforms.InterpolationMode.BILINEAR,
                                  fill=0),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
