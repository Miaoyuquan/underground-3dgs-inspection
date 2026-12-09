# Hangzhou 4-Site Underground Parking Garage Multimodal Benchmark

This directory documents the dataset schema, release archives, checksums, and split protocols for the four-site underground infrastructure benchmark described in **Section 4** of:

> **Engineering-Informed Perception and Planning for Underground Infrastructure Inspection**  
> Xu Miao<sup>a</sup>, Zejian Liu<sup>a</sup>, Yun Zhao<sup>b,c</sup>, Tangwei Mi<sup>a,*</sup>, Yuxi Zhao<sup>a,*</sup>  
> <sup>a</sup> Institute of Structural Engineering, Zhejiang University · <sup>b</sup> School of Civil Engineering, Chongqing University · <sup>c</sup> Zhejiang Construction Engineering Quality Inspection Station  
> <sup>*</sup> Corresponding authors: `tmi@zju.edu.cn` (T.W. Mi), `yxzhao@zju.edu.cn` (Y.X. Zhao)

---

## 1. Site Overview (Table 2)

All four facilities are active subterranean reinforced concrete parking garages in Hangzhou, China, totaling **1,674 m²** at a uniform **3.5 m** clear height, paired with **12 FARO Focus S350** terrestrial laser scanning (TLS) stations (**311M** raw scan points in `296 min`) and mobile 4K/60 fps RGB streams (**30 min** total, **`9.9×` faster**):

| Space | Layout | Scale | Area (m²) | Height (m) | Occupancy | RH (%)<sup>*</sup> | TLS Stations | Raw TLS Points (M) | TLS Time (min) | Mobile RGB Stream | RGB Time (min) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|
| `Space 1` | Regular | Small | 206 | 3.5 | High | 80 | 4 | 100 | 101 | 4K, 60 fps | 9 |
| `Space 2` | Regular | Large | 507 | 3.5 | Low | 85 | 4 | 100 | 96 | 4K, 60 fps | 9 |
| `Space 3` | Regular | Large | 507 | 3.5 | High | 85 | 2 | 54 | 47 | 4K, 60 fps | 5 |
| `Space 4` | Irregular | Large | 454 | 3.5 | High | 75 | 2 | 57 | 52 | 4K, 60 fps | 7 |
| **Total / Summary** | **3 Regular, 1 Irregular** | **1 Small, 3 Large** | **1,674** | **3.5** | **1 Low, 3 High** | **75–85** | **12** | **311** | **296** | **4K, 60 fps** | **30 (9.9× faster)** |

<sup>*</sup>`RH` = relative humidity (logged integers).

---

## 2. Three-Layer Release Architecture (GitHub Releases `v1.0.0`)

All 9 cleaned dataset archives are hosted directly on **[GitHub Releases `v1.0.0`](https://github.com/Miaoyuquan/underground-3dgs-inspection/releases/tag/v1.0.0)** (each archive `< 217 MB` / `< 440 MB`, zero Git LFS quota). Exact file sizes and SHA-256 digests are recorded in [`manifest.json`](manifest.json) and [`SHA256SUMS.txt`](SHA256SUMS.txt).

| Layer | Release Archive (`v1.0.0`) | Scope & Organization | Size (MB) | Files | Primary Use |
|---|---|---|---:|---:|---|
| **Layer 1 · 3DGS Gaussians (6-class)** | `hangzhou_garage_01_3dgs_gaussians_data0113.zip` | `data0113` across 8 sub-scenes (`Area_1/AE`–`Area_8/A5Hm`), **2,748,760** 3DGS primitives (`0..5`) | 109.3 MiB (114.6 MB) | 57 | `GS-PTv3` (`GM-PE` + `OWCL`), orthographic projection |
| **Layer 2 · Raw TLS Scans & Instance TXTs** | `hangzhou_garage_02_tls_raw_space{1..4}.zip` | 8 scan TXTs + 541 instance annotation TXTs (`549` files total across `A1G4/B1H4`, `AH/JQ`, `AG/JP`, `AG0/AG1`) | 30.3–154.2 MiB each | 127 / 157 / 136 / 129 | Raw geometric metrology, C2C alignment, instance provenance |
| **Layer 3 · Reviewed TLS Clouds (8-class)** | `hangzhou_garage_03_tls_reviewed_space{1..4}_8class.zip` | Full-scene & sub-region reviewed TLS PLYs/NPZs/NPYs (**21,220,898** full-scene pts, labels `-1..6`) | 125.7–206.2 MiB each | 33 / 25 / 11 / 9 | Dense TLS 8-class benchmark & cleaned point-cloud reference |

---

## 3. Detailed Schemas

### 3.1 Layer 1 · Real 6-Class 3DGS Primitives (`01_3dgs_gaussians_data0113`)

`hangzhou_garage_01_3dgs_gaussians_data0113.zip` contains 8 sub-scene folders totaling **2,748,760** verified 3D Gaussian Splatting primitives:

| Sub-Scene | Area Path | Primitives (`N`) | Present Classes (`segment.npy`) | Raw Logit `opacity.npy` Range | Log-Scale `scale.npy` Range |
|---|---|---:|---|---|---|
| `Area 1` | `Area_1/AE` | 375,591 | `{0, 1, 2, 3, 4, 5}` | `[-5.98, 16.66]` | `[-18.56, 0.21]` |
| `Area 2` | `Area_2/EH` | 266,806 | `{0, 1, 2, 3, 4, 5}` | `[-5.98, 15.43]` | `[-17.50, 0.25]` |
| `Area 3` | `Area_3/BH` | 444,830 | `{0, 1, 2, 3, 4, 5}` | `[-6.10, 14.41]` | `[-15.97, -0.18]` |
| `Area 4` | `Area_4/KQ` | 258,893 | `{0, 1, 2, 3, 4, 5}` | `[-6.08, 16.21]` | `[-15.30, -0.17]` |
| `Area 5` | `Area_5/AG` | 290,942 | `{0, 1, 2, 3, 4, 5}` | `[-6.29, 15.19]` | `[-14.64, -0.25]` |
| `Area 6` | `Area_6/JP` | 239,172 | `{1, 2, 3, 4, 5}` | `[-6.02, 14.92]` | `[-15.38, -0.17]` |
| `Area 7` | `Area_7/A5H1` | 413,058 | `{0, 1, 2, 3, 4, 5}` | `[-6.23, 12.79]` | `[-17.73, 0.42]` |
| `Area 8` | `Area_8/A5Hm` | 459,468 | `{0, 1, 2, 3, 4, 5}` | `[-6.15, 15.41]` | `[-17.74, -0.27]` |
| **Total** | **8 Areas** | **2,748,760** | **`0..5` (6 classes)** | **`[-6.29, 16.66]`** | **`[-18.56, 0.42]`** |

Each `Area_*/*/` directory stores **7 point-aligned `.npy` arrays**:
- `coord.npy` (`float32`, `(N, 3)`): Gaussian centers $\boldsymbol{\mu}_i \in \mathbb{R}^3$ (m)
- `color.npy` (`uint8`, `(N, 3)`): Degree-0 RGB color values in `[0, 255]`
- `opacity.npy` (`float32`, `(N, 1)`): **Raw pre-activation logit opacity** in `[-6.29, 16.66]` (must apply sigmoid $\alpha_i = 1 / (1 + \exp(-o_i)) \in (0, 1)$!)
- `rotation.npy` (`float32`, `(N, 4)`): Unnormalized quaternion $(w, x, y, z)$, normalized via $\hat{\mathbf{q}}_i = \mathbf{q}_i / \|\mathbf{q}_i\|_2 \mapsto \mathbf{R}_i \in \mathrm{SO}(3)$
- `scale.npy` (`float32`, `(N, 3)`): **Log-scale parameters** in `[-18.56, 0.42]`, activated via $\mathbf{s}_i = \exp(\text{scale}) \in \mathbb{R}_+^3$
- `segment.npy` (`int16`, `(N,)`): Six-class structural annotation (`0..5`, `< 2%` dual-annotator spot-audit mismatch)
- `instance.npy` (`int16`, `(N,)`): Per-primitive instance identifier

> **Important Note (`data0115` Excluded):** A historical intermediate export (`data0115`) replaced `opacity.npy`, `rotation.npy`, and `scale.npy` with placeholder constants (`1`, `[0, 0, 0, 1]`, `[1, 1, 1]`) and is **intentionally excluded** from the clean `v1.0.0` release so downstream `GM-PE` and `OWCL` runs always receive calibrated anisotropic covariances and raw logit opacities from `data0113`.

```python
import numpy as np
from pathlib import Path

area = Path("data/downloads/extracted/hangzhou_garage_01_3dgs_gaussians_data0113/Area_1/AE")
coord = np.load(area / "coord.npy")                               # (N, 3) float32
color = np.load(area / "color.npy").astype(np.float32) / 255.0    # (N, 3) in [0, 1]
opacity_logit = np.load(area / "opacity.npy").reshape(-1)         # raw logit in [-6.29, 16.66]
alpha = 1.0 / (1.0 + np.exp(-np.clip(opacity_logit, -60.0, 60.0)))  # calibrated alpha_i in (0, 1)
scale_m = np.exp(np.clip(np.load(area / "scale.npy"), -20.0, 20.0))  # positive scales (m)
quat = np.load(area / "rotation.npy")                             # (N, 4) (w, x, y, z)
segment = np.load(area / "segment.npy")                           # (N,) int16 in {0..5}
instance = np.load(area / "instance.npy")                         # (N,) int16
```

#### Six-Class Semantic Taxonomy (Table 3) & 2D Floor Plan Palette

| ID | Class (Abbr.) | Physical Definition | Pooled Share | 2D Floor Plan Role (`512 × 512`, `0.05 m/px`) |
|---:|---|---|---:|---|
| `0` | `Background (Bg)` | Non-target walls, ceilings, MEP conduits, fixtures | 42% | RGB `(0, 0, 0)` (Channel 0) |
| `1` | `Floor (Fl)` | Concrete floor slab surface | 10% | Discarded (`Background`) |
| `2` | `Vehicle (Veh)` | Parked motor vehicles | 14% | Discarded (`Background`, creates occlusion) |
| `3` | `Beam (Bm)` | Overhead reinforced concrete beams | 17% | RGB `(0, 255, 0)` (Channel 2) |
| `4` | `Column (Col)` | Vertical reinforced concrete columns | 15% | RGB `(0, 0, 255)` (Channel 1) |
| `5` | `Joint (Jt)` | Beam–column intersection regions | 2% | RGB `(255, 0, 0)` (Channel 3, highest priority) |

Orthographic Z-projection (`src/completion/orthographic_projection.py`) enforces priority `Joint > Column > Beam > Background`.

---

### 3.2 Layer 2 · Raw TLS Scans & Instance Annotations (`02_tls_raw_space1..4`)

Four per-site archives (`hangzhou_garage_02_tls_raw_space{1..4}.zip`) preserve the original FARO scan point clouds and `541` instance annotation `.txt` files (`549` files total; repacked cleanly to stay well below Git's `100 MB` blob cap):

- `Space 1` (`127` files): sub-regions `A1G4`, `B1H4`
- `Space 2` (`157` files): sub-regions `AH`, `JQ`
- `Space 3` (`136` files): sub-regions `AG`, `JP`
- `Space 4` (`129` files): sub-regions `AG0`, `AG1`

---

### 3.3 Layer 3 · Reviewed 8-Class Full-Scene TLS Clouds (`03_tls_reviewed_space1..4_8class`)

Each `hangzhou_garage_03_tls_reviewed_space{1..4}_8class.zip` delivers cleaned, QA-verified full-scene TLS `PLY` clouds, label arrays (`NPZ`/`NPY`), and schema metadata (with `.Hxrx2R` rsync temp files, `.DS_Store`, internal QA `.docx`/`.pdf` reports, and `audit/`/`history/` logs stripped):

| Space | Primary Full-Scene PLY | Full-Scene Points | Additional Cleaned Files Included |
|---|---|---:|---|
| `Space 1` | `Space1_FinalQA_r05/Space1_Full_8Class.ply` | 2,921,310 | `Space1_AnnotatedRegion_8Class.ply`, `splits/{A1G4,B1H4}_*`, `training/Space1_*.npz` |
| `Space 2` | `Space2_Complete_Delivery/01_PointCloud/Raw2/Raw2_8class.ply` | 3,349,250 | `01_PointCloud/AH_JQ/Space2_{AH,JQ,merged}_8class.ply` (`1,393,555` pts), `*.npz`/`*.npy` |
| `Space 3` | `Space3_8class/Space3_raw_8class.ply` | 7,394,176 | `Space3_{AG,JP}_8class.ply`, `Space3_labels.npz`, `class_schema.json` |
| `Space 4` | `Space4_final_review_r004/Space4_8class_full.ply` | 7,556,162 | `Space4_labels.npy`, `Space4_labels_and_sources.npz`, `Space4_8class_color_preview.ply` |
| **Total** | **4 Full-Scene TLS Clouds** | **21,220,898** | **Zero temp/audit artifacts (`2,100` dev files stripped)** |

**Eight-Label TLS Taxonomy (`-1..6`):**

| ID | Class Name | Description |
|---:|---|---|
| `-1` | `ignore` | Unassigned / excluded from supervised loss |
| `0` | `ground` | Ground / parking floor surface |
| `1` | `slab` | Overhead concrete roof / floor slab |
| `2` | `column` | Vertical reinforced concrete column |
| `3` | `beam` | Overhead reinforced concrete beam |
| `4` | `wall` | Structural shear / perimeter wall |
| `5` | `vehicle` | Parked motor vehicle |
| `6` | `service` | Overhead MEP pipes, ducts, trays, and utilities |

> **Schema Independence Notice:** Layer 3 (`-1..6`) TLS clouds do **not** define a separate beam–column `Joint` class, and their point coordinates/ordering are independent of Layer 1 (`0..5`) 3DGS primitives (and in Space 2, `Raw2_8class.ply` and `AH_JQ` are independent domains). Never copy labels by row index across layers or concatenate `Raw2` with `AH_JQ`.

---

## 4. Benchmark Splits (Section 3.5)

- **3D Semantic Segmentation (`GS-PTv3`):** Within-space 50/50 geometric midline split across Spaces 1–4 (`split_within_space_midline`: right 50% training half-cloud, spatially disjoint left 50% held-out validation half-cloud; spherical crops are sampled strictly within each pre-split half-cloud so crops never cross the midline).
- **Topology Completion & HARP Planning:** Cross-space unseen-layout split (`Spaces 1–2` training; unseen `Space 3` regular and `Space 4` irregular testing).

---

## 5. Download & Verification

Download all 9 verified Release archives (`~1.09 GiB` total) and verify SHA-256 digests against [`SHA256SUMS.txt`](SHA256SUMS.txt) and [`manifest.json`](manifest.json):

```bash
# Download all 9 Release assets and verify SHA-256 checksums
python scripts/download_data.py --all

# Verify existing downloads against SHA-256 manifest without re-downloading
python scripts/download_data.py --verify-only

# Optional: fetch only the 6-class 3DGS Gaussians (~109 MiB) and extract
python scripts/download_data.py --only 3dgs --extract
```

For quick self-contained verification without downloading field data, run `python scripts/run_end_to_end_demo.py`.

---

## 6. Licensing & Privacy Statement

- **Dual Licensing:** All source code in this repository is released under the **[MIT License](../LICENSE)**; all dataset archives (`v1.0.0`) are released under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**.
- **Privacy & Release Scope:** To protect site and individual privacy, raw mobile RGB video frames are **not** included in the public `v1.0.0` release. Only anonymised six-class 3DGS primitive arrays and registered TLS point clouds (containing no raw imagery, legible licence plates, or identifiable human faces) are distributed in `v1.0.0`.
