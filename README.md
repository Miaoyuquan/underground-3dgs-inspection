<div align="center">

# Monocular vision for autonomous inspection of underground infrastructure: Coupling 3D Gaussian splatting and latent diffusion

*Automation in Construction* (Elsevier) · Official Open-Source Reference Implementation & Multimodal Benchmark

**Xu Miao<sup>a</sup>, Zejian Liu<sup>a</sup>, Yun Zhao<sup>b,c</sup>, Yuxi Zhao<sup>a,*</sup>**

<sup>a</sup> Institute of Structural Engineering, Zhejiang University, Hangzhou 310058, China  
<sup>b</sup> School of Civil Engineering, Chongqing University, Chongqing 400045, China  
<sup>c</sup> Zhejiang Construction Engineering Quality Inspection Station, Hangzhou 310012, China  
<sup>*</sup> Corresponding author: `yxzhao@zju.edu.cn`

[![Journal: Automation in Construction](https://img.shields.io/badge/Journal-Automation%20in%20Construction-0B4F6C?style=flat-square)](https://www.sciencedirect.com/journal/automation-in-construction)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Unit Tests: 18/18 Passing](https://img.shields.io/badge/Unit%20Tests-18%2F18%20Passing-2EA043?style=flat-square&logo=githubactions&logoColor=white)](docs/ci.yml.example)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-2E7D32?style=flat-square)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-1B756D?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)
[![Dataset: Releases v1.0.0](https://img.shields.io/badge/Dataset-Releases%20v1.0.0-6E40C9?style=flat-square&logo=github&logoColor=white)](https://github.com/Miaoyuquan/underground-3dgs-inspection/releases/tag/v1.0.0)

<p>
  <a href="#overview">Overview</a> &middot;
  <a href="#benchmarks">Benchmarks</a> &middot;
  <a href="#dataset">Dataset</a> &middot;
  <a href="#quickstart">Quickstart</a> &middot;
  <a href="#reproduce">Reproduce</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

Autonomous visual inspection of unmapped, GNSS-denied underground parking garages is challenged by weak-texture concrete, low illumination, semi-transparent reconstruction floaters, parked-vehicle occlusions, and irregular multi-bay framing. Rather than discarding Gaussian geometry after 3D reconstruction, this framework propagates explicit **3D Gaussian covariance anisotropy ($\mathbf{\Sigma}_i$)** and **surface opacity ($\alpha_i$)** end-to-end across four tightly coupled modules:

1. **Stage 1 · Explicit 3D Gaussian Reconstruction & C2C Metrology** (`src/reconstruction/`): `4K` → `2K` (`2048 × 1080`) `0.5 Hz` keyframe sampling, shared COLMAP incremental SfM poses, 3D Gaussian Splatting optimization (Eqs. (1)–(2)), and `Sim(3)` / `SE(3)` Umeyama + ICP Cloud-to-Cloud (C2C) verification against terrestrial laser scanning (TLS).
2. **Stage 2 · Gaussian-Informed 3D Semantic Segmentation (`GS-PTv3`)** (`src/segmentation/`): Multi-order space-filling curve serialization (`z`, `z-trans`, `hilbert`, `hilbert-trans`), `0.10 m` highest-opacity representative voxelization, **Gaussian-Manifold Positional Encoding (`GM-PE`)** (Algorithm 1 & Eq. (3)), and **Opacity-Weighted Confidence Loss (`OWCL`)** (Eqs. (4)–(5)) across six semantic classes (`Bg`, `Fl`, `Veh`, `Bm`, `Col`, `Jt`).
3. **Stage 3 · Orthographic Projection & Generative Topology Completion** (`src/completion/`): Priority gravity-aligned Z-projection (`Joint > Column > Beam > Background`) onto `512 × 512 × 4` grids (`0.05 m/px`), 3-channel RGB palette VAE encoding, Pix2Pix baseline (Eq. (6)), and **Conditional Latent Diffusion Model (`LDM`)** with deterministic 50-step DDIM sampling (`η = 0.0`, Eq. (7)).
4. **Stage 4 · Hierarchical Adaptive Ray-Cast Planning (`HARP`)** (`src/planning/`): Stage I interior beam-mask graph extraction (Eq. (8)), strict non-endpoint planarization (Eq. (9)), and collinear fragment stitching (Eq. (10)) coupled with Stage II global `B_h → B_v` chain ordering, contiguous dual-sided ray casting with explicit lateral cap `s_max` (Eq. (11)), boustrophedon sweeps (Eq. (12)), and invariant closed column orbits.

<p align="center">
  <img src="assets/framework_overview.png" alt="End-to-End 3DGS-to-LDM-to-HARP Framework Overview" width="100%"/>
</p>

### Visual Showcase & Headline Results

<table>
  <tr>
    <td width="63%" valign="middle">
      <a href="assets/demo_harp_vs_greedy.png">
        <img src="assets/demo_harp_vs_greedy.png" alt="Synthetic Garage Demo: Greedy Heuristic (H0) vs. Full HARP (H3)" width="100%"/>
      </a>
    </td>
    <td width="37%" valign="middle">
      <strong>Headline Quantitative Gains (Hangzhou 4-Site Benchmark)</strong>
      <ul>
        <li><strong>3DGS Metrology:</strong> <code>0.0668 m</code> 4-site mean C2C MAE in <code>14.25 min</code> post-SfM (<code>19.2×</code> faster than MVS <code>273.75 min</code>); all 4 garages <code>&lt; 0.10 m</code> (Space 4: <code>0.0836 m</code>); <code>9.9×</code> faster capture (RGB <code>30 min</code> vs. TLS <code>296 min</code>).</li>
        <li><strong>GS-PTv3 Parsing:</strong> <code>74.68%</code> mIoU / <code>92.39%</code> mAcc (Beam <code>76.64%</code> IoU / <code>92.02%</code> Acc, Joint <code>61.03%</code> IoU / <code>93.65%</code> Acc, Column <code>51.87%</code> IoU / <code>99.36%</code> Acc).</li>
        <li><strong>LDM Completion:</strong> <code>86.54%</code> (Space 3), <code>74.79%</code> (Space 4), and <code>80.66%</code> 8-cell macro-mean mIoU on unseen layouts (<code>+28.4 pp</code> over Pix2Pix <code>52.30%</code>).</li>
        <li><strong>HARP Planning:</strong> <code>39.4–50.6%</code> shorter beam paths at <code>98.2–99.5%</code> coverage (Space 3: <code>743.90 m</code>; Space 4: <code>653.43 m</code> / combined <code>729.13 m</code> at <code>99.1%</code>).</li>
      </ul>
    </td>
  </tr>
</table>

---

## Quickstart

### Installation

```bash
git clone https://github.com/Miaoyuquan/underground-3dgs-inspection.git
cd underground-3dgs-inspection

python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

All canonical hyperparameters from Section 3.5 are locked in [`configs/default_config.yaml`](configs/default_config.yaml).

### Quickstart & Reproducibility Table

| Task | Command | Expected Runtime | Output |
|---|---|---:|---|
| **1. End-to-End Synthetic Demo** | `python scripts/run_end_to_end_demo.py` | ~15–75 s (GPU/CPU) | `outputs/demo_summary.json`, `outputs/demo_harp_vs_greedy.png`, `outputs/synthetic_garage_3dgs.ply` |
| **2. Mathematical & CI Unit Tests** | `python -m unittest discover -s tests -v` | ~30 s | `18/18` passing checks covering Eqs. `(1)–(12)`, Algorithm 1, `M0–M3`, and `H0–H3` |
| **3. Download & Verify Benchmark** | `python scripts/download_data.py --all && python scripts/download_data.py --verify-only` | Network-bound (~1.09 GiB) | 9 verified ZIPs in `data/downloads/` matching [`data/SHA256SUMS.txt`](data/SHA256SUMS.txt) |
| **4. Module Smoke & Ablation CLIs** | `python -m src.segmentation.train_seg --variant M3 --synthetic-smoke` | ~5–20 s | `GS-PTv3` (`M0–M3`) or `Pix2Pix`/`LDM` validation mIoU & mAcc metrics |

---

## Repository Structure

```text
underground-3dgs-inspection/
├── docs/ci.yml.example              # GitHub Actions Python 3.10 CI (18/18 unit tests + blob hygiene)
├── CITATION.cff                          # Valid CFF 1.2.0 citation metadata
├── LICENSE                               # MIT License (source code)
├── pyproject.toml & requirements.txt     # Package metadata & pinned dependencies
├── assets/
│   ├── framework_overview.png            # Graphical abstract (4-stage pipeline)
│   └── demo_harp_vs_greedy.png           # Synthetic H0 vs. H3 planning & ablation plot
├── configs/
│   └── default_config.yaml               # Canonical Section 3.5 hyperparameters
├── data/
│   ├── README.md                         # Full 3-layer dataset schema, Table 2 profile & CC BY 4.0 license
│   ├── manifest.json                     # Exact asset manifest, sizes, exclusions & SHA-256 digests
│   └── SHA256SUMS.txt                    # Authoritative SHA-256 checksums for Releases v1.0.0
├── scripts/
│   ├── download_data.py                  # One-command GitHub Releases v1.0.0 downloader & verifier
│   └── run_end_to_end_demo.py            # Self-contained 4-stage synthetic garage pipeline
├── src/
│   ├── __init__.py                       # YAML configuration loader
│   ├── reconstruction/                   # Stage 1: 0.5 Hz sampling, COLMAP/3DGS I/O, Sim(3)/SE(3) C2C
│   ├── segmentation/                     # Stage 2: Hilbert/Morton serialization, GM-PE, OWCL, GS-PTv3
│   ├── completion/                       # Stage 3: Orthographic projection, Pix2Pix, Conditional LDM + DDIM
│   └── planning/                         # Stage 4: HARP planarization, stitching, ray casting & Greedy H0
└── tests/
    └── test_all_modules.py               # 18 unit tests verifying Eqs. (1)-(12) and end-to-end smoke
```

---

## Benchmarks

All numbers below reproduce the locked *Automation in Construction* field evaluation across four active Hangzhou underground parking garages (`Spaces 1–4`).

### 1. 3D Reconstruction Accuracy & Speed (Table 4)

| Space | MVS MAE (m) | NeRF MAE (m) | **3DGS MAE (m)** | MVS Time (min) | NeRF Time (min) | **3DGS Time (min)** |
|---|---:|---:|---:|---:|---:|---:|
| `Space 1` (Regular) | **0.0300** | 0.0738 | 0.0520 | 164 | **7** | 9 |
| `Space 2` (Regular) | 0.0977 | 0.1354 | **0.0666** | 311 | 17 | **16** |
| `Space 3` (Regular) | 0.1137 | 0.0744 | **0.0649** | 315 | 17 | **15** |
| `Space 4` (Irregular) | 0.4122 | 0.1367 | **0.0836** | 305 | **16** | 17 |
| **4-Site Mean** | **0.1634** | **0.1051** | **0.0668** | **273.75** | **14.25 (`19.2×`)** | **14.25 (`19.2×`)** |

Field capture across all 4 garages required **30 min** via mobile 4K/60 fps RGB vs. **296 min** via 12-station FARO Focus S350 TLS (**`9.9×` faster**).

### 2. Six-Class 3D Semantic Segmentation & `M0–M3` Ablation (Tables 5, 6, S1, S4)

| Model / Variant | GM-PE | OWCL | mIoU (%) | mAcc (%) | Beam IoU / Acc (%) | Joint IoU / Acc (%) | Column IoU / Acc (%) | Params / Time |
|---|:---:|:---:|---:|---:|---:|---:|---:|---|
| Swin3D | — | — | 56.35 | 71.21 | 52.07 / 86.41 | 22.11 / 24.09 | 54.37 / 92.03 | 11.4M / 19.4 h |
| SPUNet | — | — | 68.42 | 82.22 | 61.58 / 74.50 | 47.23 / 66.18 | **58.99** / 94.79 | 21.8M / **8.7 h** |
| `M0`: PTv3 (Base) | — | — | 72.04 | 85.46 | 69.00 / 80.42 | 53.82 / 67.34 | 57.33 / 93.64 | 11.8M / 10.8 h |
| `M1`: PTv3 + GM-PE | ● | — | 73.58 | 88.92 | 73.48 / 86.24 | 56.97 / 80.03 | 56.12 / 95.88 | 11.8M / 11.1 h |
| `M2`: PTv3 + OWCL | — | ● | 72.89 | 89.76 | 72.18 / 87.36 | 56.22 / 83.13 | 53.48 / 97.85 | 11.8M / 10.9 h |
| **`M3`: GS-PTv3 (Full)** | ● | ● | **74.68** | **92.39** | **76.64 / 92.02** | **61.03 / 93.65** | 51.87 / **99.36** | 11.8M / 11.2 h |

Super-additive `2 × 2` factorial synergy: $\Delta_{\mathrm{syn}}(\mathrm{mIoU}) = +0.25\text{ pp}$ and $\Delta_{\mathrm{syn}}(\mathrm{Joint\ IoU}) = +1.66\text{ pp}$.

### 3. Cross-Space Generative Topology Completion (Table S2)

| Unseen Test Site (Trained on Spaces 1–2) | Model | Background IoU | Column IoU | Beam IoU | Joint IoU | mIoU |
|---|---|---:|---:|---:|---:|---:|
| `Space 3` (Regular) | Pix2Pix | 89.94% | 62.17% | 70.97% | 58.16% | 70.31% |
| `Space 3` (Regular) | **Conditional LDM** | **91.43%** | **88.45%** | **84.75%** | **81.54%** | **86.54%** |
| `Space 4` (Irregular) | Pix2Pix | 67.92% | 15.56% | 34.12% | 19.54% | 34.29% |
| `Space 4` (Irregular) | **Conditional LDM** | **92.92%** | **68.56%** | **75.12%** | **62.54%** | **74.79%** |
| **8-Cell Macro Mean** | Pix2Pix / **LDM** | — | — | — | — | 52.30% / **80.66%** (`+28.4 pp`) |

### 4. Inspection Path Planning & `H0–H3` Ablation (Tables 7, S3, S5)

| Variant | Stage I | Stage II | Space 3 Beam Length (Cov.) | Space 4 Beam Length (Cov.) | Space 4 Combined (+Col) | Column Orbits (100.0% Cov.) |
|---|:---:|:---:|---|---|---|---:|
| `H0`: Traditional Greedy | — | — | 1504.55 m (99.1%) | 1078.84 m (89.4%) | 1154.54 m (94.7%) | Space 3: 135.29 m (12 orbits) |
| `H1`: + Stage I | ● | — | 812.40 m (99.2%) | 718.60 m (92.6%) | 794.30 m (96.3%) | Space 4: 75.70 m (8 orbits) |
| `H2`: + Stage II | — | ● | 1388.20 m (99.4%) | 992.50 m (95.4%) | 1068.20 m (97.7%) | *(Invariant across H0–H3)* |
| **`H3`: HARP (Full)** | ● | ● | **743.90 m (99.5%, `-50.6%`)** | **653.43 m (98.2%, `-39.4%`)** | **729.13 m (99.1%)** | **135.29 m / 75.70 m (100.0%)** |

---

## Dataset

Curated multimodal captures across four operational Hangzhou underground parking garages (`1,674 m²`, `3.5 m` height, `311M` raw TLS scan points across `12` stations, `RH 75–85`, and `30 min` privacy-anonymized 4K mobile RGB) are distributed as **9 clean archives (`< 217 MB` each; zero Git LFS quota)** on **[GitHub Releases `v1.0.0`](https://github.com/Miaoyuquan/underground-3dgs-inspection/releases/tag/v1.0.0)**.

### Three-Layer Point Cloud Release Summary

| Layer | Release Asset (`v1.0.0`) | Contents & Scale | Size | Schema |
|---|---|---|---:|---|
| **Layer 1 · 3DGS Gaussians** | `hangzhou_garage_01_3dgs_gaussians_data0113.zip` | `01_3dgs_gaussians_data0113`: **2,748,760** real 3DGS primitives across 8 areas (`Area_1/AE`–`Area_8/A5Hm`) | 109.3 MiB | 7 `.npy` keys (`0..5` 6-class) |
| **Layer 2 · Raw TLS & Annotations** | `hangzhou_garage_02_tls_raw_space{1..4}.zip` | `02_tls_raw_space1..4`: **549** raw TXT files across `A1G4/B1H4`, `AH/JQ`, `AG/JP`, `AG0/AG1` | 30.3–154.2 MiB | Raw scan + instance TXTs |
| **Layer 3 · Reviewed TLS (8-Class)** | `hangzhou_garage_03_tls_reviewed_space{1..4}_8class.zip` | `03_tls_reviewed_space1..4_8class`: **21,220,898** (`21.22M`) full-scene reviewed TLS points | 125.7–206.2 MiB | Clean PLY/NPZ/NPY (`-1..6`) |

See [`data/README.md`](data/README.md) for per-area counts, the exclusion notice for legacy `data0115`, and full 6-class / 8-class taxonomies.

### One-Command Download & Checksum Verification

```bash
# Download all 9 Release v1.0.0 archives and verify SHA-256 checksums
python scripts/download_data.py --all

# Verify downloaded files against data/SHA256SUMS.txt without re-downloading
python scripts/download_data.py --verify-only

# Optional: download & extract only the 6-class 3DGS Gaussians (~109 MiB)
python scripts/download_data.py --only 3dgs --extract
```

### Loading Calibrated 3DGS Opacities (`opacity.npy`)

Standard 3DGS optimization exports **raw pre-activation logit opacities** (`opacity.npy` in `[-6.29, 16.66]`) and log-scales (`scale.npy` in `[-18.56, 0.42]`). Always activate them with sigmoid and exponential before running `GM-PE` or `OWCL`:

```python
import numpy as np

opacity_logit = np.load("Area_1/AE/opacity.npy").reshape(-1)        # raw logits [-6.29, 16.66]
alpha = 1.0 / (1.0 + np.exp(-np.clip(opacity_logit, -60.0, 60.0)))  # calibrated alpha_i in (0, 1)
scale_m = np.exp(np.clip(np.load("Area_1/AE/scale.npy"), -20.0, 20.0))
```

---

## Reproduce

### 1. Stage 1 · COLMAP SfM & 3DGS Commands / PLY Inspection

```bash
python -m src.reconstruction.colmap_3dgs_pipeline --mode print-commands --image-dir data/Space4/rgb_2k_0.5hz --workspace-dir outputs/Space4_colmap
python -m src.reconstruction.colmap_3dgs_pipeline --mode inspect-ply --ply outputs/synthetic_garage_3dgs.ply
```

### 2. Stage 2 · GS-PTv3 `2 × 2` Factorial Ablation (`M0–M3`)

Toggle `--variant` across `M0` (`PTv3 Base`), `M1` (`+GM-PE`), `M2` (`+OWCL`), and `M3` (`Full GS-PTv3`):

```bash
python -m src.segmentation.train_seg --variant M0 --epochs 200 --synthetic-smoke
python -m src.segmentation.train_seg --variant M1 --epochs 200 --synthetic-smoke
python -m src.segmentation.train_seg --variant M2 --epochs 200 --synthetic-smoke
python -m src.segmentation.train_seg --variant M3 --epochs 200 --synthetic-smoke
```

### 3. Stage 3 · Structural Topology Completion (`Pix2Pix` & `Conditional LDM`)

```bash
python -m src.completion.train_completion --model pix2pix --epochs 20 --synthetic-smoke
python -m src.completion.train_completion --model ldm --epochs 20 --synthetic-smoke
```

### 4. Stage 4 · HARP `2 × 2` Factorial Ablation (`H0–H3`)

```python
from src import load_config
from src.planning import HARPPlanner, evaluate_plan

cfg = load_config()
planner = HARPPlanner(cfg)

plan_h0 = planner.plan(floorplan_map, enable_stage1=False, enable_stage2=False, variant_name="H0")  # Traditional Greedy
plan_h1 = planner.plan(floorplan_map, enable_stage1=True,  enable_stage2=False, variant_name="H1")  # + Stage I
plan_h2 = planner.plan(floorplan_map, enable_stage1=False, enable_stage2=True,  variant_name="H2")  # + Stage II
plan_h3 = planner.plan(floorplan_map, enable_stage1=True,  enable_stage2=True,  variant_name="H3")  # Full HARP

metrics_h3 = evaluate_plan(plan_h3, floorplan_map)
```

### 5. Unit Test Verification Suite

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If this codebase or the Hangzhou 4-Site Underground Parking Garage Benchmark helps your research, please cite:

```bibtex
@article{miao2026underground,
  title   = {Monocular vision for autonomous inspection of underground infrastructure: Coupling 3D Gaussian splatting and latent diffusion},
  author  = {Miao, Xu and Liu, Zejian and Zhao, Yun and Zhao, Yuxi},
  journal = {Automation in Construction},
  year    = {2026},
  note    = {Under review}
}
```

## License & Acknowledgements

- **Source Code:** Licensed under the [MIT License](LICENSE).
- **Dataset (`v1.0.0`):** Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
- **Funding:** Supported by the National Natural Science Foundation of China (Grant No. 52378202).
