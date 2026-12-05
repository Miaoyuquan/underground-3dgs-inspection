"""Sim(3) / SE(3) Umeyama alignment and KDTree Cloud-to-Cloud (C2C) metrology evaluator.

Matches Section 3.6 & 5.1.2 (C2C MAE, SD against TLS reference with 0.10 m tolerance).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class AlignmentResult:
    """Rigid/Similarity alignment result mapping reconstructed points into TLS frame."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    matrix_4x4: np.ndarray
    aligned_points: np.ndarray


@dataclass
class C2CMetrics:
    """Cloud-to-Cloud distance error metrics relative to millimeter-level TLS reference."""

    mae_m: float
    sd_m: float
    rmse_m: float
    median_m: float
    p95_m: float
    within_tolerance_ratio: float
    tolerance_m: float
    passes_tolerance: bool
    direction: str
    alignment_dof: str
    alignment: AlignmentResult | None = None


def umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    allow_scale: bool = True,
) -> AlignmentResult:
    """Closed-form Umeyama Sim(3) (7-DoF) or SE(3) (6-DoF) point alignment.

    Finds c > 0, R in SO(3), t in R^3 minimizing sum_i || dst_i - (c R src_i + t) ||^2.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must have identical shape (N, 3).")
    n = src.shape[0]
    if n < 3:
        raise ValueError("At least 3 corresponding points are required for 3D alignment.")

    mu_x = src.mean(axis=0)
    mu_y = dst.mean(axis=0)
    x_c = src - mu_x
    y_c = dst - mu_y

    var_x = float(np.mean(np.sum(x_c * x_c, axis=1)))
    cov_xy = (y_c.T @ x_c) / float(n)

    u, d, vt = np.linalg.svd(cov_xy)
    s = np.eye(3, dtype=np.float64)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        s[2, 2] = -1.0

    rot = u @ s @ vt
    if allow_scale:
        if var_x < 1e-15:
            scale = 1.0
        else:
            scale = float(np.sum(d * np.diag(s)) / var_x)
    else:
        scale = 1.0

    trans = mu_y - scale * (rot @ mu_x)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = scale * rot
    mat[:3, 3] = trans
    aligned = scale * (src @ rot.T) + trans

    return AlignmentResult(
        scale=scale,
        rotation=rot,
        translation=trans,
        matrix_4x4=mat,
        aligned_points=aligned,
    )


def icp_align(
    src: np.ndarray,
    dst: np.ndarray,
    allow_scale: bool = True,
    max_iters: int = 30,
    tol: float = 1e-6,
    trim_ratio: float = 0.95,
    max_samples: int = 20000,
    seed: int = 42,
) -> AlignmentResult:
    """Iterative Closest Point refinement under Sim(3) or SE(3) using KDTree."""
    src_full = np.asarray(src, dtype=np.float64)
    dst_full = np.asarray(dst, dtype=np.float64)

    rng = np.random.default_rng(seed)
    if src_full.shape[0] > max_samples:
        idx = rng.choice(src_full.shape[0], size=max_samples, replace=False)
        src_work = src_full[idx].copy()
    else:
        src_work = src_full.copy()

    # Coarse initialization: match centroids and isotropic scale spread before ICP
    mu_src = src_work.mean(axis=0)
    mu_dst = dst_full.mean(axis=0)
    if allow_scale:
        std_src = float(np.sqrt(np.mean(np.sum((src_work - mu_src) ** 2, axis=1))))
        std_dst = float(np.sqrt(np.mean(np.sum((dst_full - mu_dst) ** 2, axis=1))))
        init_scale = std_dst / max(std_src, 1e-12)
    else:
        init_scale = 1.0

    tree = cKDTree(dst_full)

    # Evaluate coarse candidates: 4 proper PCA alignments + 24 Z-axis yaw angles
    best_init_mat = np.eye(4, dtype=np.float64)
    best_init_err = float("inf")
    probe_n = min(1500, len(src_work))
    probe_idx = rng.choice(len(src_work), size=probe_n, replace=False)
    probe_pts = src_work[probe_idx]

    cand_rotations: list[np.ndarray] = []
    # PCA principal-axis candidates (handles arbitrary 3D roll/pitch/yaw)
    _, _, vt_src = np.linalg.svd(src_work - mu_src, full_matrices=False)
    _, _, vt_dst = np.linalg.svd(dst_full - mu_dst, full_matrices=False)
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        r_pca = vt_dst.T @ np.diag(signs) @ vt_src
        if np.linalg.det(r_pca) < 0:
            r_pca[:, 2] *= -1.0
        cand_rotations.append(r_pca)

    for yaw in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
        cy, sy = np.cos(yaw), np.sin(yaw)
        cand_rotations.append(np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64))

    for r_cand in cand_rotations:
        t_cand = mu_dst - init_scale * (r_cand @ mu_src)
        cand_pts = init_scale * (probe_pts @ r_cand.T) + t_cand
        d_probe, _ = tree.query(cand_pts, workers=-1)
        med_err = float(np.median(d_probe))
        if med_err < best_init_err:
            best_init_err = med_err
            best_init_mat = np.eye(4, dtype=np.float64)
            best_init_mat[:3, :3] = init_scale * r_cand
            best_init_mat[:3, 3] = t_cand

    total_mat = best_init_mat
    prev_mean = float("inf")
    cur_pts = (src_work @ total_mat[:3, :3].T) + total_mat[:3, 3]

    for it in range(max_iters):
        dists, nn_idx = tree.query(cur_pts, workers=-1)
        if 0.0 < trim_ratio < 1.0:
            k = max(3, int(round(trim_ratio * len(dists))))
            keep = np.argpartition(dists, k - 1)[:k]
        else:
            keep = np.arange(len(dists))

        # Warm-up rigid SE(3) first for 8 iterations so noisy correspondences do not shrink scale
        step_allow_scale = allow_scale and (it >= 8)
        step = umeyama_alignment(cur_pts[keep], dst_full[nn_idx[keep]], allow_scale=step_allow_scale)
        cur_pts = step.scale * (cur_pts @ step.rotation.T) + step.translation
        total_mat = step.matrix_4x4 @ total_mat

        mean_d = float(np.mean(dists[keep]))
        if it >= 10 and abs(prev_mean - mean_d) < tol:
            break
        prev_mean = mean_d

    rot_scale = total_mat[:3, :3]
    scale = float(np.cbrt(max(np.linalg.det(rot_scale), 1e-18)))
    rot = rot_scale / max(scale, 1e-12)
    trans = total_mat[:3, 3]
    aligned_full = (src_full @ rot_scale.T) + trans

    return AlignmentResult(
        scale=scale,
        rotation=rot,
        translation=trans,
        matrix_4x4=total_mat,
        aligned_points=aligned_full,
    )


def compute_c2c_metrics(
    recon_pts: np.ndarray,
    tls_pts: np.ndarray,
    align: bool = True,
    align_dof: str = "Sim3",
    direction: str = "recon_to_tls",
    tolerance_m: float = 0.10,
    run_icp: bool = True,
) -> C2CMetrics:
    """Evaluate C2C MAE, SD, and engineering tolerance compliance against TLS reference."""
    recon = np.asarray(recon_pts, dtype=np.float64)
    tls = np.asarray(tls_pts, dtype=np.float64)
    allow_scale = align_dof.lower() == "sim3"

    alignment_res: AlignmentResult | None = None
    if align:
        if run_icp:
            alignment_res = icp_align(recon, tls, allow_scale=allow_scale)
        else:
            if recon.shape != tls.shape:
                raise ValueError("Direct non-ICP alignment requires equal point counts with 1-to-1 correspondence.")
            alignment_res = umeyama_alignment(recon, tls, allow_scale=allow_scale)
        recon_eval = alignment_res.aligned_points
    else:
        recon_eval = recon

    if direction == "recon_to_tls":
        tree = cKDTree(tls)
        dists, _ = tree.query(recon_eval, workers=-1)
    elif direction == "tls_to_recon":
        tree = cKDTree(recon_eval)
        dists, _ = tree.query(tls, workers=-1)
    else:
        raise ValueError(f"Unsupported c2c_direction: {direction}")

    mae = float(np.mean(dists))
    sd = float(np.std(dists, ddof=0))
    rmse = float(np.sqrt(np.mean(dists ** 2)))
    median = float(np.median(dists))
    p95 = float(np.percentile(dists, 95))
    within_ratio = float(np.mean(dists <= tolerance_m))

    return C2CMetrics(
        mae_m=mae,
        sd_m=sd,
        rmse_m=rmse,
        median_m=median,
        p95_m=p95,
        within_tolerance_ratio=within_ratio,
        tolerance_m=float(tolerance_m),
        passes_tolerance=mae <= tolerance_m,
        direction=direction,
        alignment_dof=align_dof,
        alignment=alignment_res,
    )
