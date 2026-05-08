"""Preprocessing utilities for chest X-ray feature extraction.

Pipeline order:

    raw JPEG  ->  load_grayscale  ->  resize_keep_aspect  ->  apply_clahe
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np


PathLike = Union[str, Path]


def load_grayscale(path: PathLike) -> np.ndarray:
    """Load an image from disk as a single-channel uint8 array.

    X-rays are physically grayscale, so we read directly with
    ``cv2.IMREAD_GRAYSCALE`` to avoid the implicit BGR->Gray conversion that
    ``cv2.imread`` would apply if the file happened to be saved as RGB.

    Parameters
    ----------
    path : str | Path
        Absolute or relative path to the image file.

    Returns
    -------
    np.ndarray
        Single-channel uint8 image of shape (H, W).

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If OpenCV could not decode the file.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")

    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {p}")
    return img


def resize_keep_aspect(
    img: np.ndarray,
    target: Tuple[int, int] = (224, 224),
    pad_value: int = 0,
) -> np.ndarray:
    """Resize ``img`` to ``target`` (H, W) while preserving aspect ratio.

    Implements the standard "letterbox" technique: scale by the smaller of
    ``target_h / h`` and ``target_w / w`` so the full image fits, then pad the
    remaining axis symmetrically. This matters for medical images because
    distorting the aspect ratio (plain cv2.resize to a square) would warp rib
    geometry and bias subsequent gradient filters.

    Parameters
    ----------
    img : np.ndarray
        Input grayscale image (H, W) or BGR (H, W, 3).
    target : tuple of int, default (224, 224)
        Desired output size as ``(target_h, target_w)``.
    pad_value : int, default 0
        Constant value used to pad the unfilled border (0 = black, matching
        the natural background of an X-ray).

    Returns
    -------
    np.ndarray
        Image with shape (target_h, target_w[, C]) and the same dtype as
        ``img``.
    """
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")

    target_h, target_w = target
    h, w = img.shape[:2]

    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    return cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )


def apply_clahe(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast-Limited Adaptive Histogram Equalization.

    CLAHE is preferred over global histogram equalization for chest X-rays
    because lung fields and the mediastinum have very different baseline
    intensities; a single global mapping tends to wash out subtle alveolar
    opacities. CLAHE works on small tiles (default 8x8) and clips the
    histogram to avoid amplifying noise.

    Parameters
    ----------
    img : np.ndarray
        Single-channel uint8 image.
    clip_limit : float, default 2.0
        Threshold for contrast limiting. Higher values produce stronger
        contrast at the cost of noise amplification.
    tile_grid_size : tuple of int, default (8, 8)
        Number of tiles per row and column.

    Returns
    -------
    np.ndarray
        Single-channel uint8 image with locally enhanced contrast.
    """
    if img.dtype != np.uint8:
        raise TypeError(f"CLAHE expects uint8 input, got dtype {img.dtype}")
    if img.ndim != 2:
        raise ValueError(f"CLAHE expects a single-channel image, got shape {img.shape}")

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)
