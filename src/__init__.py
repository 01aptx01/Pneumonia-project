"""Chest X-ray feature-extraction pipeline.

Public API re-exports for convenient access from the demo notebook:

    from src import (
        load_grayscale, resize_keep_aspect, apply_clahe,
        sobel_magnitude, laplacian,
        compare_panel, overlay_edges,
        find_dataset_root, sample_paths,
    )
"""

from .preprocessing import apply_clahe, load_grayscale, resize_keep_aspect
from .filters import laplacian, sobel_magnitude
from .visualize import compare_panel, overlay_edges
from .utils import find_dataset_root, sample_paths

__all__ = [
    "load_grayscale",
    "resize_keep_aspect",
    "apply_clahe",
    "sobel_magnitude",
    "laplacian",
    "compare_panel",
    "overlay_edges",
    "find_dataset_root",
    "sample_paths",
]
