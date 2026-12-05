"""Self-contained 4-stage synthetic underground parking garage end-to-end demo.

Synthesizes a multi-bay regular + skewed-irregular underground garage with:
  - wide tapered perimeter girders & flared beam-column joints
  - exposed beam cantilevers & discrete vertical columns
  - parked vehicles inducing line-of-sight occlusion
  - overhead MEP conduits & walls (Background)
  - semi-transparent 3DGS floaters (low opacity) vs dense concrete splats

Executes Stages 1-4 (Reconstruction/C2C, GS-PTv3 M0-M3, Orthographic+Pix2Pix/LDM,
and HARP H0-H3 planning), saving outputs/demo_summary.json and outputs/demo_harp_vs_greedy.png.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

# Allow running directly as `python scripts/run_end_to_end_demo.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src import load_config
from src.reconstruction import (
    GaussianCloud,
    compute_3dgs_loss_eq2,
    compute_c2c_metrics,
    compute_keyframe_indices,
    evaluate_gaussian_density_eq1,
    read_gaussian_ply,
    rgb_to_sh_dc,
    write_gaussian_ply,
)
from src.segmentation import (
    compute_factorial_synergy,
    split_within_space_midline,
    train_segmentation_variant,
)
from src.completion import (
    ConditionalLDM,
    Pix2PixModel,
    augment_floorplan_pair,
    compute_completion_metrics,
    decode_rgb_to_classes,
    encode_classes_to_rgb,
    project_3d_semantics_to_2d,
    train_completion_model,
)
from src.planning import (
    HARPPlanner,
    evaluate_plan,
    plot_harp_vs_greedy,
)


def _draw_thick_segment(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    half_width_start: float,
    half_width_end: float,
    value: int,
) -> None:
    """Rasterize a (possibly tapered) line segment onto integer 2D canvas."""
    h, w = canvas.shape
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    steps = max(2, int(math.ceil(dist * 2.0)))
    xs = np.linspace(x0, x1, steps)
    ys = np.linspace(y0, y1, steps)
    ws = np.linspace(half_width_start, half_width_end, steps)
    yy, xx = np.ogrid[:h, :w]

    min_x = max(0, int(math.floor(min(x0, x1) - max(half_width_start, half_width_end) - 2)))
    max_x = min(w, int(math.ceil(max(x0, x1) + max(half_width_start, half_width_end) + 2)))
    min_y = max(0, int(math.floor(min(y0, y1) - max(half_width_start, half_width_end) - 2)))
    max_y = min(h, int(math.ceil(max(y0, y1) + max(half_width_start, half_width_end) + 2)))

    sub_y, sub_x = np.mgrid[min_y:max_y, min_x:max_x]
    mask = np.zeros_like(sub_x, dtype=bool)
    for px, py, hw in zip(xs, ys, ws):
        mask |= ((sub_x - px) ** 2 + (sub_y - py) ** 2) <= (hw * hw)
    canvas[min_y:max_y, min_x:max_x][mask] = value


def build_synthetic_garage_floorplan(map_size: int = 512) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Construct a 512x512 (25.6m x 25.6m @ 0.05m/px) regular + skewed irregular garage.

    Includes:
      - Compact regular grid bays (~60 px = 3.0 m) where 2-bay chords (<140 px) cause
        unplanarized overlapping & diagonal crossings under Greedy (H0)
      - Skewed irregular wing with wider spans (>140 px) & tapered girders (half-width 4-7.8 px)
      - Flared beam-column joints and 18 px cantilevered perimeter overhang stubs
    Returns:
        (complete_map, occluded_map, column_centers_px)
        Class IDs: 0=Background, 1=Column, 2=Beam, 3=Joint
    """
    gt = np.zeros((map_size, map_size), dtype=np.int64)

    joints: list[tuple[float, float]] = [
        # Row 0
        (70.0, 90.0), (130.0, 90.0), (190.0, 90.0), (250.0, 90.0), (326.0, 106.0), (430.0, 128.0),
        # Row 1
        (70.0, 152.0), (130.0, 152.0), (190.0, 152.0), (250.0, 152.0), (332.0, 170.0), (438.0, 198.0),
        # Row 2
        (70.0, 214.0), (130.0, 214.0), (190.0, 214.0), (250.0, 214.0), (340.0, 238.0), (446.0, 274.0),
        # Row 3 (skewed irregular wing with >140 px span on rightmost bay)
        (130.0, 286.0), (198.0, 294.0), (274.0, 314.0), (358.0, 344.0), (456.0, 386.0),
    ]

    beam_edges = [
        # Row 0 (tapered wide perimeter girder on right)
        (0, 1, 4.0, 4.0), (1, 2, 4.0, 4.0), (2, 3, 4.0, 4.5), (3, 4, 4.5, 6.5), (4, 5, 6.5, 7.8),
        # Row 1
        (6, 7, 4.0, 4.0), (7, 8, 4.0, 4.0), (8, 9, 4.0, 4.5), (9, 10, 4.5, 5.5), (10, 11, 5.5, 7.0),
        # Row 2
        (12, 13, 4.0, 4.0), (13, 14, 4.0, 4.0), (14, 15, 4.0, 4.5), (15, 16, 4.5, 6.0), (16, 17, 6.0, 7.5),
        # Row 3 (skewed wing)
        (18, 19, 4.5, 5.0), (19, 20, 5.0, 6.5), (20, 21, 6.5, 7.5), (21, 22, 7.5, 7.8),
        # Vertical spans
        (0, 6, 4.0, 4.0), (6, 12, 4.0, 4.0),
        (1, 7, 4.0, 4.0), (7, 13, 4.0, 4.0), (13, 18, 4.0, 4.5),
        (2, 8, 4.0, 4.0), (8, 14, 4.0, 4.0), (14, 19, 4.0, 5.0),
        (3, 9, 4.0, 4.0), (9, 15, 4.0, 4.5), (15, 20, 4.5, 6.0),
        (4, 10, 5.5, 5.5), (10, 16, 5.5, 6.0), (16, 21, 6.0, 7.0),
        (5, 11, 7.0, 7.5), (11, 17, 7.5, 7.8), (17, 22, 7.8, 7.8),
    ]
    for a, b, hw0, hw1 in beam_edges:
        _draw_thick_segment(gt, joints[a], joints[b], hw0, hw1, 2)

    # Exposed cantilevered perimeter beam stubs (20 px beyond end joints -> requires d_ext)
    _draw_thick_segment(gt, joints[5], (449.0, 132.0), 7.5, 7.5, 2)
    _draw_thick_segment(gt, joints[22], (474.0, 394.0), 7.5, 7.5, 2)
    _draw_thick_segment(gt, joints[12], (70.0, 234.0), 4.0, 4.0, 2)
    _draw_thick_segment(gt, joints[18], (130.0, 306.0), 4.5, 4.5, 2)

    # Flared beam-column joint pads (compact enough for interior K=20 edge sampling >= 0.80)
    for idx, (jx, jy) in enumerate(joints):
        r = 5.5 if idx in {4, 5, 10, 11, 16, 17, 21, 22} else 3.2
        _draw_thick_segment(gt, (jx, jy), (jx + 0.1, jy + 0.1), r, r, 3)

    # Discrete vertical columns flanking bays (separate closed perimeter orbits)
    col_centers = [
        (54.0, 120.0), (114.0, 120.0), (174.0, 120.0), (234.0, 120.0),
        (54.0, 182.0), (114.0, 182.0), (174.0, 182.0), (312.0, 204.0),
        (114.0, 250.0), (260.0, 274.0),
    ]
    for cx, cy in col_centers:
        r0, r1 = int(round(cy)) - 4, int(round(cy)) + 5
        c0, c1 = int(round(cx)) - 4, int(round(cx)) + 5
        gt[r0:r1, c0:c1] = 1

    # Simulate vehicle- & utility-induced occlusion fragmentation on raw orthographic input
    occ = gt.copy()
    occlusion_boxes = [
        (138, 166, 95, 125),
        (78, 104, 210, 245),
        (225, 265, 360, 415),
        (295, 340, 225, 270),
    ]
    for y0, y1, x0, x1 in occlusion_boxes:
        occ[y0:y1, x0:x1] = 0

    return gt, occ, col_centers


def synthesize_3d_garage_gaussians(
    gt_map: np.ndarray,
    col_centers: list[tuple[float, float]],
    resolution_m_per_px: float = 0.05,
    seed: int = 42,
) -> tuple[GaussianCloud, np.ndarray]:
    """Lift 2D garage layout into a 6-class 3D Gaussian cloud + TLS reference points."""
    rng = np.random.default_rng(seed)
    h, w = gt_map.shape
    half_fov = 0.5 * h * resolution_m_per_px

    def px_to_xy(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mx = -half_fov + (xs + 0.5) * resolution_m_per_px
        my = half_fov - (ys + 0.5) * resolution_m_per_px
        return mx, my

    pts_list, lbl_list, scale_list, op_list, rgb_list = [], [], [], [], []

    # 1. Floor slab (Class 1: Floor)
    fy, fx = np.mgrid[40:472:8, 40:472:8]
    mx, my = px_to_xy(fx.ravel().astype(np.float32), fy.ravel().astype(np.float32))
    mz = rng.normal(0.0, 0.02, size=len(mx)).astype(np.float32)
    n_fl = len(mx)
    pts_list.append(np.stack([mx, my, mz], axis=1))
    lbl_list.append(np.full(n_fl, 1, dtype=np.int64))
    scale_list.append(np.tile([0.14, 0.14, 0.005], (n_fl, 1)).astype(np.float32))
    op_list.append(rng.uniform(0.88, 0.99, size=n_fl).astype(np.float32))
    rgb_list.append(np.tile([0.22, 0.45, 0.45], (n_fl, 1)).astype(np.float32))

    # 2. Overhead Beams (Class 3: Beam) sampled from gt_map == 2
    by, bx = np.where(gt_map == 2)
    sel_b = rng.choice(len(bx), size=min(1400, len(bx)), replace=False)
    mx, my = px_to_xy(bx[sel_b].astype(np.float32), by[sel_b].astype(np.float32))
    mz = np.full(len(mx), 3.15, dtype=np.float32) + rng.normal(0.0, 0.04, size=len(mx)).astype(np.float32)
    n_bm = len(mx)
    pts_list.append(np.stack([mx, my, mz], axis=1))
    lbl_list.append(np.full(n_bm, 3, dtype=np.int64))
    scale_list.append(np.tile([0.16, 0.08, 0.004], (n_bm, 1)).astype(np.float32))
    op_list.append(rng.uniform(0.86, 0.99, size=n_bm).astype(np.float32))
    rgb_list.append(np.tile([0.12, 0.40, 0.32], (n_bm, 1)).astype(np.float32))

    # 3. Beam-Column Joints (Class 5: Joint) sampled from gt_map == 3
    jy, jx = np.where(gt_map == 3)
    sel_j = rng.choice(len(jx), size=min(420, len(jx)), replace=False)
    mx, my = px_to_xy(jx[sel_j].astype(np.float32), jy[sel_j].astype(np.float32))
    mz = np.full(len(mx), 3.18, dtype=np.float32) + rng.normal(0.0, 0.03, size=len(mx)).astype(np.float32)
    n_jt = len(mx)
    pts_list.append(np.stack([mx, my, mz], axis=1))
    lbl_list.append(np.full(n_jt, 5, dtype=np.int64))
    scale_list.append(np.tile([0.10, 0.10, 0.005], (n_jt, 1)).astype(np.float32))
    op_list.append(rng.uniform(0.84, 0.98, size=n_jt).astype(np.float32))
    rgb_list.append(np.tile([0.82, 0.65, 0.25], (n_jt, 1)).astype(np.float32))

    # 4. Vertical Columns (Class 4: Column) extruded z in [0.1, 3.0]
    cy, cx = np.where(gt_map == 1)
    sel_c = rng.choice(len(cx), size=min(500, len(cx)), replace=False)
    mx, my = px_to_xy(cx[sel_c].astype(np.float32), cy[sel_c].astype(np.float32))
    mz = rng.uniform(0.15, 2.95, size=len(mx)).astype(np.float32)
    n_col = len(mx)
    pts_list.append(np.stack([mx, my, mz], axis=1))
    lbl_list.append(np.full(n_col, 4, dtype=np.int64))
    scale_list.append(np.tile([0.005, 0.08, 0.18], (n_col, 1)).astype(np.float32))
    op_list.append(rng.uniform(0.88, 0.99, size=n_col).astype(np.float32))
    rgb_list.append(np.tile([0.38, 0.62, 0.56], (n_col, 1)).astype(np.float32))

    # 5. Parked Vehicles (Class 2: Vehicle) creating clutter below bays
    n_veh = 450
    veh_centers_px = [(110.0, 138.0), (248.0, 140.0), (175.0, 222.0), (330.0, 250.0)]
    vx = np.concatenate([rng.uniform(cx0 - 16, cx0 + 16, size=n_veh // 4 + 1) for cx0, _ in veh_centers_px])[:n_veh]
    vy = np.concatenate([rng.uniform(cy0 - 10, cy0 + 10, size=n_veh // 4 + 1) for _, cy0 in veh_centers_px])[:n_veh]
    mx, my = px_to_xy(vx.astype(np.float32), vy.astype(np.float32))
    mz = rng.uniform(0.2, 1.45, size=n_veh).astype(np.float32)
    pts_list.append(np.stack([mx, my, mz], axis=1))
    lbl_list.append(np.full(n_veh, 2, dtype=np.int64))
    scale_list.append(rng.uniform(0.05, 0.12, size=(n_veh, 3)).astype(np.float32))
    op_list.append(rng.uniform(0.82, 0.98, size=n_veh).astype(np.float32))
    rgb_list.append(np.tile([0.75, 0.85, 0.72], (n_veh, 1)).astype(np.float32))

    # 6. Overhead MEP pipes & perimeter walls + semi-transparent 3DGS floaters (Class 0: Background)
    n_bg = 650
    # Dense overhead pipes/walls (high opacity) + semi-transparent floaters (low opacity)
    mx = rng.uniform(-10.0, 10.0, size=n_bg).astype(np.float32)
    my = rng.uniform(-10.0, 10.0, size=n_bg).astype(np.float32)
    mz = np.where(np.arange(n_bg) % 2 == 0, rng.uniform(2.55, 2.85, size=n_bg), rng.uniform(0.5, 3.4, size=n_bg)).astype(np.float32)
    pts_list.append(np.stack([mx, my, mz], axis=1))
    lbl_list.append(np.full(n_bg, 0, dtype=np.int64))
    scale_list.append(rng.uniform(0.02, 0.14, size=(n_bg, 3)).astype(np.float32))
    op_bg = np.where(np.arange(n_bg) % 2 == 0, rng.uniform(0.75, 0.95, size=n_bg), rng.uniform(0.02, 0.14, size=n_bg)).astype(np.float32)
    op_list.append(op_bg)
    rgb_list.append(np.tile([0.65, 0.28, 0.20], (n_bg, 1)).astype(np.float32))

    xyz = np.concatenate(pts_list, axis=0).astype(np.float32)
    labels = np.concatenate(lbl_list, axis=0).astype(np.int64)
    scale = np.concatenate(scale_list, axis=0).astype(np.float32)
    opacity = np.concatenate(op_list, axis=0).astype(np.float32)
    rgb = np.clip(np.concatenate(rgb_list, axis=0) + rng.normal(0.0, 0.03, size=(len(xyz), 3)), 0.0, 1.0).astype(np.float32)
    quat = rng.normal(size=(len(xyz), 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True).clip(min=1e-8)

    cloud = GaussianCloud(
        xyz=xyz,
        scale=scale,
        quat=quat,
        opacity=opacity,
        sh_dc=rgb_to_sh_dc(rgb),
        rgb=rgb,
        labels=labels,
    )
    # TLS reference cloud (dense clean geometry without low-opacity floaters)
    solid_mask = opacity >= 0.5
    tls_pts = xyz[solid_mask] + rng.normal(0.0, 0.002, size=(int(solid_mask.sum()), 3)).astype(np.float32)
    return cloud, tls_pts


def run_demo(
    output_dir: str | Path = "outputs",
    seg_epochs: int = 20,
    comp_epochs: int = 4,
) -> dict:
    t0 = time.perf_counter()
    cfg = load_config()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build synthetic regular + skewed-irregular garage
    gt_map, occ_map, col_centers = build_synthetic_garage_floorplan(
        map_size=cfg["completion"]["map_size"]
    )
    cloud, tls_pts = synthesize_3d_garage_floorplan_tuple = synthesize_3d_garage_gaussians(
        gt_map, col_centers, resolution_m_per_px=cfg["planning"]["map_resolution_m_per_px"]
    )

    # ------------------------------------------------------------------
    # Stage 1: Reconstruction Keyframes, PLY I/O, Eq. (1)-(2), Sim(3) C2C
    # ------------------------------------------------------------------
    kf_idx = compute_keyframe_indices(
        num_frames=3600, source_fps=60.0, target_hz=cfg["reconstruction"]["keyframe_hz"]
    )
    ply_path = out_dir / "synthetic_garage_3dgs.ply"
    write_gaussian_ply(ply_path, cloud)
    cloud_reloaded = read_gaussian_ply(ply_path)

    # Verify Eq. (1) & Eq. (2)
    dens = evaluate_gaussian_density_eq1(
        torch.from_numpy(cloud_reloaded.xyz[:16]),
        torch.from_numpy(cloud_reloaded.xyz[:16]),
        torch.from_numpy(cloud_reloaded.scale[:16]),
        torch.from_numpy(cloud_reloaded.quat[:16]),
        torch.from_numpy(cloud_reloaded.opacity[:16]),
    )
    img_a = torch.rand(1, 3, 32, 32)
    loss_3dgs = compute_3dgs_loss_eq2(
        img_a,
        (img_a + 0.02).clamp(0.0, 1.0),
        lambda_dssim=cfg["reconstruction"]["gs_lambda_dssim"],
    )

    # Apply random Sim(3) drift to solid surface points and recover alignment against TLS
    rng = np.random.default_rng(42)
    solid_xyz = cloud_reloaded.xyz[cloud_reloaded.opacity >= 0.5].astype(np.float64)
    theta = 0.42
    rot_true = np.array(
        [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    )
    drifted_xyz = 1.08 * (solid_xyz @ rot_true.T) + np.array([2.5, -1.7, 0.4]) + rng.normal(0.0, 0.025, size=solid_xyz.shape)
    c2c = compute_c2c_metrics(
        drifted_xyz,
        tls_pts,
        align=True,
        align_dof=cfg["reconstruction"]["c2c_alignment_dof"],
        direction=cfg["reconstruction"]["c2c_direction"],
        tolerance_m=cfg["reconstruction"]["engineering_tolerance_m"],
        run_icp=True,
    )

    # ------------------------------------------------------------------
    # Stage 2: GS-PTv3 Semantic Segmentation (M0-M3 Factorial Smoke Run)
    # ------------------------------------------------------------------
    train_cloud, val_cloud = split_within_space_midline(cloud_reloaded, axis=0)
    seg_cfg = cfg["segmentation"]
    m_results: dict[str, dict] = {}
    for variant in ("M0", "M1", "M2", "M3"):
        res = train_segmentation_variant(
            [train_cloud],
            [val_cloud],
            variant=variant,
            preset="lite",
            epochs=seg_epochs,
            lr=seg_cfg["lr"],
            weight_decay=seg_cfg["weight_decay"],
            warmup_ratio=seg_cfg["warmup_ratio"],
            voxel_size_m=seg_cfg["voxel_size_m"],
            max_crop_points=seg_cfg["max_crop_points"],
            cfg=cfg,
            device=device,
            seed=42,
        )
        m_results[variant] = {
            "params": res["params"],
            "best_miou_pct": round(res["best_miou"] * 100.0, 2),
            "best_macc_pct": round(res["best_macc"] * 100.0, 2),
            "beam_iou_pct": round(res["iou_per_class"][3] * 100.0, 2),
            "joint_iou_pct": round(res["iou_per_class"][5] * 100.0, 2),
        }
    syn_miou = compute_factorial_synergy(
        m_results["M0"]["best_miou_pct"],
        m_results["M1"]["best_miou_pct"],
        m_results["M2"]["best_miou_pct"],
        m_results["M3"]["best_miou_pct"],
    )

    # ------------------------------------------------------------------
    # Stage 3: Orthographic Projection + Pix2Pix & Conditional LDM Smoke
    # ------------------------------------------------------------------
    proj_map, proj_onehot = project_3d_semantics_to_2d(
        cloud_reloaded.xyz,
        cloud_reloaded.labels,
        map_size=cfg["completion"]["map_size"],
        resolution_m_per_px=cfg["planning"]["map_resolution_m_per_px"],
        priority=cfg["completion"]["z_projection_priority"],
        splat_radius_px=2,
    )
    # Verify lossless RGB palette codec round-trip
    rgb_encoded = encode_classes_to_rgb(torch.from_numpy(proj_map))
    cls_decoded, _ = decode_rgb_to_classes(rgb_encoded)
    assert torch.equal(cls_decoded.squeeze(0), torch.from_numpy(proj_map)), "Palette round-trip mismatch!"

    # Train/evaluate lightweight Pix2Pix & Conditional LDM on 128x128 resized maps
    gt_128 = gt_map[::4, ::4]
    occ_128 = occ_map[::4, ::4]
    y_oh_128 = np.eye(4, dtype=np.float32)[gt_128]
    x_oh_128 = np.eye(4, dtype=np.float32)[occ_128]
    aug_pairs = [augment_floorplan_pair(x_oh_128, y_oh_128, seed=10 + i, num_occlusions=2) for i in range(3)]
    aug_pairs.insert(0, (x_oh_128, y_oh_128))

    p2p_res = train_completion_model(
        "pix2pix",
        train_pairs=aug_pairs,
        val_pairs=[(x_oh_128, y_oh_128)],
        epochs=comp_epochs,
        lr=cfg["completion"]["lr"],
        lambda_l1=cfg["completion"]["pix2pix_lambda_l1"],
        device=device,
    )
    ldm_res = train_completion_model(
        "ldm",
        train_pairs=aug_pairs,
        val_pairs=[(x_oh_128, y_oh_128)],
        epochs=comp_epochs,
        vae_pretrain_epochs=comp_epochs,
        lr=cfg["completion"]["lr"],
        diffusion_timesteps=cfg["completion"]["diffusion_timesteps"],
        ddim_steps=cfg["completion"]["ddim_steps"],
        ddim_eta=cfg["completion"]["ddim_eta"],
        device=device,
    )

    # ------------------------------------------------------------------
    # Stage 4: HARP Path Planning (H0-H3 Ablation Comparison)
    # ------------------------------------------------------------------
    planner = HARPPlanner(cfg)
    plan_cfg = cfg["planning"]
    res_m = float(plan_cfg["map_resolution_m_per_px"])
    swath_r = float(plan_cfg["coverage_swath_radius_px"])

    h_configs = [
        ("H0", False, False),
        ("H1", True, False),
        ("H2", False, True),
        ("H3", True, True),
    ]
    plans_by_var = {}
    metrics_list = []
    h_results = {}
    for var_name, s1, s2 in h_configs:
        plan = planner.plan(gt_map, enable_stage1=s1, enable_stage2=s2, variant_name=var_name)
        met = evaluate_plan(plan, gt_map, resolution_m_per_px=res_m, swath_radius_px=swath_r)
        plans_by_var[var_name] = plan
        metrics_list.append(met)
        h_results[var_name] = {
            "beam_length_m": round(met.beam_length_m, 2),
            "beam_coverage_pct": round(met.beam_coverage_pct, 2),
            "column_orbits": met.column_orbits_count,
            "column_length_m": round(met.column_length_m, 2),
            "column_coverage_pct": round(met.column_coverage_pct, 2),
            "combined_length_m": round(met.combined_length_m, 2),
            "equal_weight_coverage_pct": round(met.equal_weight_coverage_pct, 2),
            "raw_edges": len(plan.beam_edges_raw),
            "final_edges": len(plan.beam_edges_final),
        }

    assert h_results["H3"]["beam_length_m"] < h_results["H0"]["beam_length_m"], (
        f"Expected HARP H3 beam length < Greedy H0, got {h_results['H3']} vs {h_results['H0']}"
    )
    assert h_results["H3"]["beam_coverage_pct"] >= h_results["H0"]["beam_coverage_pct"], (
        f"Expected HARP H3 beam coverage >= Greedy H0, got {h_results['H3']} vs {h_results['H0']}"
    )

    fig_path = plot_harp_vs_greedy(
        class_map=gt_map,
        greedy_plan=plans_by_var["H0"],
        greedy_metrics=metrics_list[0],
        harp_plan=plans_by_var["H3"],
        harp_metrics=metrics_list[3],
        ablation_metrics=metrics_list,
        output_path=out_dir / "demo_harp_vs_greedy.png",
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "device": device,
        "elapsed_s": round(elapsed, 2),
        "stage1_reconstruction": {
            "keyframes_sampled_0_5hz": len(kf_idx),
            "num_gaussians": len(cloud_reloaded),
            "eq1_peak_density_mean": round(float(torch.diag(dens).mean().item()), 4),
            "eq2_3dgs_loss": round(float(loss_3dgs.item()), 5),
            "c2c_mae_m": round(c2c.mae_m, 5),
            "c2c_sd_m": round(c2c.sd_m, 5),
            "passes_0_10m_tolerance": bool(c2c.passes_tolerance),
        },
        "stage2_segmentation_m0_m3": {
            **m_results,
            "synergy_miou_pp": round(syn_miou, 2),
        },
        "stage3_completion": {
            "orthographic_shape": list(proj_onehot.shape),
            "pix2pix_last_loss": round(p2p_res["last_loss"], 4),
            "pix2pix_val_miou_pct": round(p2p_res["val_metrics"].miou * 100.0, 2),
            "ldm_last_loss": round(ldm_res["last_loss"], 4),
            "ldm_val_miou_pct": round(ldm_res["val_metrics"].miou * 100.0, 2),
        },
        "stage4_planning_h0_h3": h_results,
        "artifacts": {
            "ply": str(ply_path),
            "figure": str(fig_path),
        },
    }

    summary_path = out_dir / "demo_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_demo(REPO_ROOT / "outputs")
