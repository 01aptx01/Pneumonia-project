---
name: cxr-feature-extraction-pipeline
overview: Build a modular Python library plus a demo Jupyter notebook that preprocesses chest X-rays (aspect-preserving resize + CLAHE) and extracts features using Sobel gradient magnitude and a 5x5 Laplacian filter, with side-by-side comparison and edge-overlay visualizations and a discussion section on CNN integration.
todos:
  - id: scaffold
    content: Create folder structure (src/, notebooks/, outputs/, data/), requirements.txt, .gitignore, and an updated README.md
    status: completed
  - id: preprocessing
    content: "Implement src/preprocessing.py: load_grayscale, resize_keep_aspect (letterbox), apply_clahe"
    status: completed
  - id: filters
    content: "Implement src/filters.py: sobel_magnitude (ksize=3) and laplacian (ksize=5) with uint8 normalization"
    status: completed
  - id: visualize
    content: "Implement src/visualize.py: compare_panel (1xN grid) and overlay_edges (thresholded green blend)"
    status: completed
  - id: utils
    content: "Implement src/utils.py: find_dataset_root and sample_paths helpers tolerant to Kaggle layout variations"
    status: completed
  - id: notebook
    content: Build notebooks/feature_extraction_demo.ipynb with the 6-section narrative, importing from src/, and saving figures to outputs/
    status: completed
  - id: readme
    content: Write README.md with setup, Kaggle CLI commands (both variants), how to run the notebook, and a results thumbnail reference
    status: completed
isProject: false
---

## Goal

Deliver a university-level, well-documented feature-extraction pipeline for the Kaggle *Chest X-Ray Images (Pneumonia)* dataset, packaged as **(a)** a reusable `src/` Python library and **(b)** a presentation-ready Jupyter notebook that imports and demos it.

## Final project structure

```text
Pneumonia-project/
├── data/                              # gitignored; populated via Kaggle CLI
├── src/
│   ├── __init__.py
│   ├── preprocessing.py               # load, aspect-preserving resize, CLAHE
│   ├── filters.py                     # Sobel magnitude, Laplacian (5x5)
│   ├── visualize.py                   # comparison grid + edge overlay
│   └── utils.py                       # path helpers, image I/O wrappers
├── notebooks/
│   └── feature_extraction_demo.ipynb  # narrative + code, the submission artefact
├── outputs/                           # figures saved by the notebook
├── requirements.txt
├── .gitignore
└── README.md                          # setup + how-to-run + brief results
```

## Architecture / data flow

```mermaid
flowchart LR
    Raw[Raw X-Ray JPEG] --> Load[load_grayscale]
    Load --> Resize[resize_keep_aspect 224x224 letterbox]
    Resize --> CLAHE[apply_clahe clip=2.0 tile=8x8]
    CLAHE --> Sobel[sobel_magnitude ksize=3]
    CLAHE --> Lap[laplacian ksize=5]
    Sobel --> Panel[compare_panel]
    Lap --> Panel
    CLAHE --> Panel
    Raw --> Panel
    Sobel --> Overlay[overlay_edges on original]
    Lap --> Overlay
    Panel --> Fig[outputs/*.png]
    Overlay --> Fig
```

## Module responsibilities (concrete signatures)

- [src/preprocessing.py](src/preprocessing.py)
  - `load_grayscale(path: str) -> np.ndarray` — `cv2.imread(..., cv2.IMREAD_GRAYSCALE)` with FileNotFound check.
  - `resize_keep_aspect(img, target=(224, 224), pad_value=0) -> np.ndarray` — letterbox resize: scale by `min(tw/w, th/h)`, then `cv2.copyMakeBorder` to pad to target. Preserves rib geometry.
  - `apply_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8)) -> np.ndarray` — `cv2.createCLAHE(...).apply(img)`. Justified vs global histeq because lung fields and mediastinum have very different baseline intensities.

- [src/filters.py](src/filters.py)
  - `sobel_magnitude(img, ksize=3) -> np.ndarray` — compute `Gx`, `Gy` with `cv2.Sobel(..., cv2.CV_64F)`, then `mag = np.sqrt(Gx**2 + Gy**2)`, normalize to uint8 with `cv2.normalize(..., 0, 255, NORM_MINMAX)`.
  - `laplacian(img, ksize=5) -> np.ndarray` — `cv2.Laplacian(img, cv2.CV_64F, ksize=5)`, take `np.abs`, normalize to uint8. Note: 5x5 Laplacian is more sensitive to broad opacities than the default 3x3.

- [src/visualize.py](src/visualize.py)
  - `compare_panel(images: list, titles: list, figsize=(16, 4), save_path=None)` — 1xN matplotlib grid for *Original / CLAHE / Sobel / Laplacian*.
  - `overlay_edges(base_gray, edges_gray, color=(0, 255, 0), alpha=0.6, threshold=40) -> np.ndarray` — convert base to BGR, threshold edges, blend with `cv2.addWeighted` only on edge pixels.

- [src/utils.py](src/utils.py)
  - `find_dataset_root() -> Path` — locate `data/chest_xray/` (handles both Kaggle layouts: `train/{NORMAL,PNEUMONIA}` and the kernel-pull layout).
  - `sample_paths(split='train', label='PNEUMONIA', n=4) -> list[Path]`.

## Notebook outline ([notebooks/feature_extraction_demo.ipynb](notebooks/feature_extraction_demo.ipynb))

1. **Title + abstract** (markdown).
2. **Setup** — `pip install -r requirements.txt`; dataset acquisition via Kaggle CLI. Document **both** commands so the student can pick one:
   - `kaggle kernels pull adinishad/chest-x-ray-images-pneumonia -p data/` (the user's command — pulls a kernel; works if that kernel ships the data).
   - `kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/ --unzip` (canonical dataset command, recommended fallback).
3. **Section 1 — Preprocessing**: load one NORMAL + one PNEUMONIA, show histograms before/after CLAHE to motivate it.
4. **Section 2 — Sobel**: explain `Gx`, `Gy`, magnitude formula \(M = \sqrt{G_x^2 + G_y^2}\); show output and discuss what edges correspond to ribs vs. opacities.
5. **Section 3 — Laplacian (5x5)**: explain second-derivative isotropy; compare to Sobel side-by-side; note higher noise sensitivity.
6. **Section 4 — Comparison panel**: 1x4 grid (Original / CLAHE / Sobel / Laplacian) for both a NORMAL and a PNEUMONIA case; save to `outputs/`.
7. **Section 5 — Edge overlay**: green Sobel edges on original to verify alignment with lung anatomy.
8. **Section 6 — Discussion**: why these filters work on medical textures (sharp rib boundaries vs. diffuse alveolar opacities) and a short paragraph on **downstream CNN integration** — e.g. stack `[CLAHE, Sobel, Laplacian]` as a 3-channel input tensor to a ResNet/VGG, or use filtered maps for attention-style auxiliary loss.

## Dependencies ([requirements.txt](requirements.txt))

`opencv-python`, `numpy`, `matplotlib`, `seaborn`, `jupyter`, `ipykernel`, `kaggle`, `pillow`. PyTorch listed as a commented optional line for the CNN extension.

## .gitignore

Ignore `data/`, `outputs/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.zip`, `kaggle.json`.

## README.md

Quickstart: clone → `pip install -r requirements.txt` → place `kaggle.json` in `~/.kaggle/` → run the dataset command → `jupyter lab notebooks/feature_extraction_demo.ipynb`. One paragraph describing each module and a thumbnail of the comparison panel.

## Out of scope (explicitly)

- Training an actual CNN classifier (mentioned only as future work in the discussion).
- Quantitative evaluation metrics — this project is a *feature extraction* pipeline, not a classifier benchmark.