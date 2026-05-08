"""Edge / gradient feature extractors for chest X-rays.

Two complementary filters:

* ``sobel_magnitude`` -- first-order, directional. Strong response on rib
  boundaries and the diaphragm.
* ``laplacian``       -- second-order, isotropic. More sensitive to the
  diffuse, cloud-like opacities characteristic of pneumonia, at the cost
  of higher noise.
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a floating-point array to uint8 [0, 255]."""
    out = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8)


def sobel_magnitude(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Compute the Sobel gradient magnitude of a grayscale image.

    The Sobel operator approximates the first derivative of intensity:

        Gx = d(I)/dx,   Gy = d(I)/dy
        M  = sqrt(Gx^2 + Gy^2)

    Locations where ``M`` is large correspond to sharp transitions in
    intensity -- typically rib edges, the heart silhouette, and the boundary
    between aerated lung and a denser pneumonia infiltrate.

    Parameters
    ----------
    img : np.ndarray
        Single-channel uint8 image (CLAHE-enhanced is recommended).
    ksize : int, default 3
        Aperture size for the Sobel kernel. Must be 1, 3, 5, or 7.

    Returns
    -------
    np.ndarray
        uint8 magnitude map of the same shape as ``img``.
    """
    if img.ndim != 2:
        raise ValueError(f"sobel_magnitude expects 2D input, got shape {img.shape}")
    if ksize not in (1, 3, 5, 7):
        raise ValueError(f"ksize must be one of 1, 3, 5, 7; got {ksize}")

    gx = cv2.Sobel(img, cv2.CV_64F, dx=1, dy=0, ksize=ksize)
    gy = cv2.Sobel(img, cv2.CV_64F, dx=0, dy=1, ksize=ksize)

    magnitude = np.sqrt(gx * gx + gy * gy)
    return _to_uint8(magnitude)


def laplacian(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Compute the absolute Laplacian (second-order) of a grayscale image.

    The Laplacian operator,

        L(I) = d^2(I)/dx^2 + d^2(I)/dy^2

    is rotationally symmetric -- it responds equally to edges in every
    direction. We use a 5x5 kernel rather than the default 3x3 because the
    larger aperture is more sensitive to the broad, low-frequency opacities
    that pneumonia produces (small kernels emphasise high-frequency rib
    detail and noise instead).

    Parameters
    ----------
    img : np.ndarray
        Single-channel uint8 image (CLAHE-enhanced is recommended).
    ksize : int, default 5
        Aperture size for the Laplacian kernel. Must be 1, 3, 5, or 7.

    Returns
    -------
    np.ndarray
        uint8 absolute-Laplacian map of the same shape as ``img``.
    """
    if img.ndim != 2:
        raise ValueError(f"laplacian expects 2D input, got shape {img.shape}")
    if ksize not in (1, 3, 5, 7):
        raise ValueError(f"ksize must be one of 1, 3, 5, 7; got {ksize}")

    lap = cv2.Laplacian(img, ddepth=cv2.CV_64F, ksize=ksize)
    return _to_uint8(np.abs(lap))
