"""Visualization helpers for the feature-extraction pipeline.

Two utilities:

* ``compare_panel`` -- a 1xN matplotlib grid for qualitative comparison.
* ``overlay_edges`` -- blend a thresholded edge map onto the original image
  so the reader can verify edges align with lung anatomy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np


PathLike = Union[str, Path]


def compare_panel(
    images: Sequence[np.ndarray],
    titles: Sequence[str],
    figsize: Optional[Tuple[float, float]] = None,
    cmap: str = "gray",
    suptitle: Optional[str] = None,
    save_path: Optional[PathLike] = None,
    dpi: int = 150,
) -> plt.Figure:
    """Plot a row of grayscale images side-by-side for qualitative comparison.

    Parameters
    ----------
    images : sequence of np.ndarray
        Grayscale uint8 images of the same spatial shape.
    titles : sequence of str
        One title per image. Must have the same length as ``images``.
    figsize : tuple of float, optional
        Figure size in inches. Defaults to ``(4 * N, 4)``.
    cmap : str, default "gray"
        Matplotlib colormap.
    suptitle : str, optional
        Optional super-title rendered above the row.
    save_path : str | Path, optional
        If provided, the figure is saved to this path with ``bbox_inches='tight'``.
    dpi : int, default 150
        Resolution used when saving.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure (also displayed inline in notebooks).
    """
    if len(images) != len(titles):
        raise ValueError(
            f"images and titles must have the same length, got {len(images)} vs {len(titles)}"
        )
    n = len(images)
    if n == 0:
        raise ValueError("compare_panel requires at least one image")

    if figsize is None:
        figsize = (4 * n, 4)

    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.02)

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)

    return fig


def overlay_edges(
    base_gray: np.ndarray,
    edges_gray: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.6,
    threshold: int = 40,
) -> np.ndarray:
    """Overlay a thresholded edge map onto a grayscale base image.

    The base is converted to BGR; edge pixels above ``threshold`` are blended
    with ``color`` using ``cv2.addWeighted``. Non-edge pixels are left
    untouched, so the lung anatomy remains visible underneath the edges.

    Parameters
    ----------
    base_gray : np.ndarray
        Single-channel uint8 image (e.g. the original X-ray after letterbox
        resize, optionally with CLAHE).
    edges_gray : np.ndarray
        Single-channel uint8 edge map of the same shape (e.g. Sobel
        magnitude or absolute Laplacian).
    color : tuple of int, default (0, 255, 0)
        Overlay colour in BGR. Defaults to green.
    alpha : float, default 0.6
        Blend weight given to the colour overlay (0 = no overlay,
        1 = colour replaces base on edge pixels).
    threshold : int, default 40
        Edge intensity above which a pixel is considered an edge.

    Returns
    -------
    np.ndarray
        BGR uint8 image, shape (H, W, 3).
    """
    if base_gray.shape != edges_gray.shape:
        raise ValueError(
            f"base and edges must have the same shape, got {base_gray.shape} vs {edges_gray.shape}"
        )
    if base_gray.ndim != 2:
        raise ValueError(f"overlay_edges expects 2D inputs, got {base_gray.ndim}D")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    base_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

    color_layer = np.zeros_like(base_bgr)
    color_layer[:] = color

    edge_mask = edges_gray > threshold

    blended = cv2.addWeighted(base_bgr, 1.0 - alpha, color_layer, alpha, 0.0)

    out = base_bgr.copy()
    out[edge_mask] = blended[edge_mask]
    return out
