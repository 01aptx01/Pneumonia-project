"""Filesystem helpers for locating the Kaggle dataset.

The Kaggle "Chest X-Ray Images (Pneumonia)" data ships as nested folders
``chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg``. Different
acquisition methods (``kaggle datasets download`` vs ``kaggle kernels pull``)
unzip into slightly different parent paths, so the helpers below tolerate
both common layouts:

    data/chest_xray/train/NORMAL/IM-0001.jpeg
    data/chest_xray/chest_xray/train/NORMAL/IM-0001.jpeg   # double-nested
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Sequence


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"

_VALID_SPLITS = ("train", "val", "test")
_VALID_LABELS = ("NORMAL", "PNEUMONIA")
_IMAGE_EXTS = (".jpeg", ".jpg", ".png")


def find_dataset_root(search_root: Optional[Path] = None) -> Path:
    """Locate the directory that contains ``train/``, ``val/``, ``test/``.

    Walks at most a few levels under ``search_root`` (default: ``./data``)
    and returns the first directory that has all three split folders.

    Parameters
    ----------
    search_root : Path, optional
        Base directory to search. Defaults to ``<project>/data``.

    Returns
    -------
    Path
        Path to the dataset root (the directory containing the splits).

    Raises
    ------
    FileNotFoundError
        If no valid layout is found beneath ``search_root``.
    """
    base = Path(search_root) if search_root else _DEFAULT_DATA_DIR
    if not base.exists():
        raise FileNotFoundError(
            f"Data directory does not exist: {base}. "
            "Run the Kaggle CLI download first (see README)."
        )

    candidates = [base]
    candidates.extend(p for p in base.iterdir() if p.is_dir())
    for parent in list(candidates):
        candidates.extend(p for p in parent.iterdir() if p.is_dir())

    for candidate in candidates:
        if all((candidate / split).is_dir() for split in _VALID_SPLITS):
            return candidate

    raise FileNotFoundError(
        f"Could not locate a chest_xray dataset root under {base}. "
        f"Expected a directory containing {_VALID_SPLITS} subfolders."
    )


def sample_paths(
    split: str = "train",
    label: str = "PNEUMONIA",
    n: int = 4,
    seed: Optional[int] = 42,
    dataset_root: Optional[Path] = None,
) -> List[Path]:
    """Return up to ``n`` random image paths from the requested split/label.

    Parameters
    ----------
    split : {"train", "val", "test"}, default "train"
    label : {"NORMAL", "PNEUMONIA"}, default "PNEUMONIA"
    n : int, default 4
        Maximum number of paths to return. If fewer images exist, all of
        them are returned.
    seed : int, optional
        Seed for reproducible sampling. Use ``None`` for non-deterministic.
    dataset_root : Path, optional
        Override the auto-detected dataset root.

    Returns
    -------
    list of Path
        Paths to the sampled images.
    """
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {_VALID_SPLITS}, got {split!r}")
    if label not in _VALID_LABELS:
        raise ValueError(f"label must be one of {_VALID_LABELS}, got {label!r}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    root = dataset_root or find_dataset_root()
    folder = root / split / label
    if not folder.is_dir():
        raise FileNotFoundError(f"Expected folder does not exist: {folder}")

    files = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    if not files:
        raise FileNotFoundError(f"No images found in {folder}")

    rng = random.Random(seed)
    rng.shuffle(files)
    return files[:n]
