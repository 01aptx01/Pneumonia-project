# Chest X-Ray Feature Extraction for Pneumonia Detection

> โปรเจกต์รายวิชา Computer Vision / Medical Imaging (3rd-year Computer Science)
> **Dataset:** [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — Kaggle (Paul Mooney)

ระบบ feature extraction pipeline สำหรับภาพเอกซเรย์ทรวงอก (chest X-ray) เพื่อช่วยตรวจหาภาวะปอดอักเสบ (pneumonia) โดยใช้เทคนิค Computer Vision แบบคลาสสิก ได้แก่ **CLAHE** (Contrast-Limited Adaptive Histogram Equalization), **Sobel** gradient magnitude และ **Laplacian filter (5×5)** พร้อมเครื่องมือ visualize เปรียบเทียบและวาง overlay ตรวจสอบกับกายวิภาคจริง

---

## คุณสมบัติหลัก

- เตรียมข้อมูลแบบ **letterbox resize** ที่รักษา aspect ratio ของซี่โครงไม่ให้บิดเบี้ยว
- ปรับ contrast ด้วย **CLAHE** ที่เหมาะกับภาพเอกซเรย์มากกว่า histogram equalization แบบทั่วไป
- สกัด feature 2 แบบที่เสริมกัน:
  - **Sobel magnitude** — first-order, directional → ขอบซี่โครง / กระบังลม / silhouette ของหัวใจ
  - **Laplacian 5×5** — second-order, isotropic → ฝ้าขุ่นแบบกระจาย (diffuse opacities) ที่บ่งชี้ pneumonia
- ฟังก์ชัน visualize สำเร็จรูป: panel เปรียบเทียบ 1×N + edge overlay สีเขียว/ฟ้า บนภาพต้นฉบับ
- โครงสร้างเป็น **library + notebook** — โหลดฟังก์ชันไปใช้ใน CNN downstream ได้ทันที
- ทำงานได้ทั้ง dataset layout ปกติ และแบบ double-nested ของ `kaggle kernels pull`

---

## โครงสร้างโปรเจกต์

```text
Pneumonia-project/
├── data/                                   # gitignored — ปลายทางของ Kaggle CLI
├── src/                                    # Python library ใช้ซ้ำได้
│   ├── __init__.py                         # public API re-exports
│   ├── preprocessing.py                    # load_grayscale, resize_keep_aspect, apply_clahe
│   ├── filters.py                          # sobel_magnitude (ksize=3), laplacian (ksize=5)
│   ├── visualize.py                        # compare_panel, overlay_edges
│   └── utils.py                            # find_dataset_root, sample_paths
├── notebooks/
│   └── feature_extraction_demo.ipynb       # ไฟล์ส่งงานหลัก — narrative + code
├── outputs/                                # gitignored — ภาพที่ notebook สร้าง
├── requirements.txt
├── .gitignore
└── README.md
```

### Data flow

```text
Raw X-Ray JPEG
     │
     ▼
load_grayscale  ────────────────────────────┐
     │                                      │
     ▼                                      │
resize_keep_aspect (224x224 letterbox)      │
     │                                      │
     ▼                                      │
apply_clahe (clip=2.0, tile=8x8)            │
     │                                      │
     ├──► sobel_magnitude (ksize=3)         │
     │                                      │
     └──► laplacian       (ksize=5)         │
                  │                         │
                  ▼                         ▼
        compare_panel  /  overlay_edges  ─► outputs/*.png
```

---

## การติดตั้ง

### 1. Clone และสร้าง virtual environment

```bash
git clone <your-repo-url> Pneumonia-project
cd Pneumonia-project

python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# หรือ Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. ตั้งค่า Kaggle API token

1. ไปที่ <https://www.kaggle.com/settings> → กด **Create New API Token** จะได้ไฟล์ `kaggle.json`
2. วางไฟล์ลงตำแหน่งต่อไปนี้
   - **Windows:** `%USERPROFILE%\.kaggle\kaggle.json`
   - **Linux / macOS:** `~/.kaggle/kaggle.json` แล้วสั่ง `chmod 600 ~/.kaggle/kaggle.json`

### 3. ดาวน์โหลด dataset

> **หมายเหตุสำคัญ** `kaggle kernels pull` ดาวน์โหลดเฉพาะ **โน้ตบุ๊กของผู้เขียน** ไม่ได้ดาวน์โหลด dataset ที่โน้ตบุ๊กใช้ ถ้าต้องการ "ภาพเอกซเรย์จริง" ให้ใช้คำสั่ง `kaggle datasets download`

**แนะนำ — คำสั่งเดียว ได้ครบ:**

```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/ --unzip
```

จะได้โครงสร้าง:

```text
data/chest_xray/
├── train/{NORMAL,PNEUMONIA}/*.jpeg     # ~5,200 ภาพ
├── val/  {NORMAL,PNEUMONIA}/*.jpeg     # 16 ภาพ
└── test/ {NORMAL,PNEUMONIA}/*.jpeg     # ~620 ภาพ
```

**ทางเลือก — ถ้าอยากได้โน้ตบุ๊กอ้างอิงของ Adi Nishad ด้วย:**

```bash
kaggle kernels pull adinishad/chest-x-ray-images-pneumonia -p notebooks/reference/
```

`find_dataset_root()` ใน [`src/utils.py`](src/utils.py) จะ auto-detect layout ทั้งสองแบบให้เอง

---

## การใช้งาน

### Run notebook

```bash
jupyter lab notebooks/feature_extraction_demo.ipynb
```

แล้วกด **Run All** — notebook จะ:

1. โหลดภาพ NORMAL + PNEUMONIA อย่างละ 1 ภาพ
2. ทำ preprocessing + Sobel + Laplacian
3. สร้างภาพเปรียบเทียบและบันทึกลง `outputs/`

### ใช้เป็น library ในสคริปต์ของคุณเอง

```python
from src import (
    load_grayscale, resize_keep_aspect, apply_clahe,
    sobel_magnitude, laplacian,
    compare_panel, overlay_edges,
)

img = load_grayscale("data/chest_xray/train/PNEUMONIA/person1_bacteria_1.jpeg")
img = resize_keep_aspect(img, target=(224, 224))
img = apply_clahe(img, clip_limit=2.0)

sobel = sobel_magnitude(img, ksize=3)
lap   = laplacian(img, ksize=5)

compare_panel(
    [img, sobel, lap],
    titles=["CLAHE", "Sobel |G|", "|Laplacian| 5x5"],
    save_path="outputs/my_demo.png",
)
```

---

## ผลลัพธ์ตัวอย่าง (Screenshots)

> ภาพทั้งหมดด้านล่างสร้างโดยอัตโนมัติเมื่อ run `feature_extraction_demo.ipynb` ให้ครบทุก cell ภาพจะถูกบันทึกใน `outputs/` และ render ในส่วนนี้ทันทีบน GitHub / VS Code preview

### 1. ผลของ CLAHE ต่อ histogram ของภาพ

ก่อนทำ CLAHE intensity จะกระจุกที่ฝั่งมืด (lung field + background) หลังทำ CLAHE intensity ถูกกระจายทั่วช่วง [0, 255] และฝ้าขุ่นในปอดเริ่มชัดขึ้น

![CLAHE histograms](outputs/01_clahe_histograms.png)

### 2. Sobel gradient magnitude — NORMAL vs PNEUMONIA

ภาพ NORMAL: ขอบซี่โครงและกระบังลมโดดเด่น พลังงาน gradient รวมตัวที่ขอบกระดูก
ภาพ PNEUMONIA: ขอบซี่โครงยังเห็น แต่มี gradient เพิ่มขึ้นในเนื้อปอดส่วนกลาง/ล่าง — สัญญาณของ infiltrate

![Sobel comparison](outputs/02_sobel_normal_vs_pneumonia.png)

### 3. Laplacian filter (5×5) — NORMAL vs PNEUMONIA

Laplacian ตอบสนองทุกทิศทางพร้อมกัน → จับ texture แบบฝ้ากระจายของ pneumonia ได้ดีกว่า Sobel แต่ noise สูงกว่าเล็กน้อย

![Laplacian comparison](outputs/03_laplacian_normal_vs_pneumonia.png)

### 4. Panel เปรียบเทียบ 4 ภาพ — Original / CLAHE / Sobel / Laplacian

**กรณี NORMAL**

![Panel NORMAL](outputs/04_panel_normal.png)

**กรณี PNEUMONIA**

![Panel PNEUMONIA](outputs/04_panel_pneumonia.png)

### 5. Edge overlay — ตรวจสอบว่า edge ตรงกับกายวิภาคจริง

วาง Sobel (สีเขียว) และ Laplacian (สีฟ้า cyan) ทับลงบนภาพต้นฉบับ ใช้ตรวจสอบเชิงคุณภาพว่า filter ตอบสนองกับโครงสร้างจริง (ซี่โครง / กระบังลม / silhouette ของหัวใจ) ไม่ใช่ noise

![Edge overlay](outputs/05_edge_overlays.png)

---

## Module reference

| Module                                          | ฟังก์ชันสาธารณะ                                              |
|-------------------------------------------------|--------------------------------------------------------------|
| [`src/preprocessing.py`](src/preprocessing.py)  | `load_grayscale`, `resize_keep_aspect`, `apply_clahe`        |
| [`src/filters.py`](src/filters.py)              | `sobel_magnitude` (ksize=3), `laplacian` (ksize=5)           |
| [`src/visualize.py`](src/visualize.py)          | `compare_panel`, `overlay_edges`                             |
| [`src/utils.py`](src/utils.py)                  | `find_dataset_root`, `sample_paths`                          |

ทุกฟังก์ชันมี docstring แบบ NumPy style และ type hints ครบ

---

## การพัฒนาต่อ — เชื่อมเข้ากับ CNN

Section 6 ของ notebook อธิบายแนวทางต่อยอดเป็นโมเดล classifier ไว้ 3 แนว:

1. **3-channel pseudo-RGB input** — stack `[CLAHE, Sobel, Laplacian]` เป็น tensor 3 channel ป้อนเข้า ResNet / DenseNet / EfficientNet ที่ pretrain บน ImageNet โมเดลจะ converge เร็วขึ้นเพราะ first conv layer ตอบสนองกับ Sobel-/Laplacian-like filter อยู่แล้ว
2. **Attention prior** — ใช้ Laplacian map เป็น soft saliency คูณกับ spatial attention weights เพื่อบีบให้โมเดลโฟกัสบริเวณฝ้าขุ่น
3. **Interpretability baseline** — ใช้ filter map เป็น baseline เปรียบเทียบกับ Grad-CAM ตอน evaluate

ถ้าต้องการลองจริง เปิด comment ของ PyTorch ใน [`requirements.txt`](requirements.txt) แล้วติดตั้งเพิ่ม:

```bash
pip install torch>=2.1.0 torchvision>=0.16.0
```

> **หมายเหตุ** การเทรน CNN จริงและการวัด accuracy เป็น **out of scope** ของโปรเจกต์นี้ — ขอบเขตคือ feature extraction pipeline เท่านั้น

---

## ขีดจำกัด (Limitations)

- Filter ทำงานในระดับ pixel — ไม่ได้ "รู้กายวิภาค" Sobel ตอบสนองกับ pacemaker lead พอ ๆ กับซี่โครง downstream classifier ต้องเรียนรู้ที่จะแยก artifact เอง
- ค่า `clip_limit` และ `tile_grid_size` ของ CLAHE เป็น hyperparameter ที่ค่า default (2.0, 8×8) เหมาะกับภาพส่วนใหญ่แต่ไม่ได้ optimal กับเครื่องเอกซเรย์ทุกรุ่น
- Pipeline เป็น unsupervised — ไม่ได้แยก NORMAL/PNEUMONIA ด้วยตัวเอง ต้องส่งต่อให้ CNN

---

## License

โปรเจกต์เพื่อการศึกษา (educational use) — ไม่มี license อย่างเป็นทางการ
