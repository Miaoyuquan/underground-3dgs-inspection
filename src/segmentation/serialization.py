"""3D-to-1D Multi-Order Spatial Serialization & 0.1 m Representative Voxelization.

Implements Z-order (Morton), transposed Z-order, Hilbert, and transposed Hilbert
space-filling curves plus representative highest-opacity 0.1 m voxel downsampling
(Section 3.3 & Section 3.5).
"""

from __future__ import annotations

import numpy as np
import torch

from src.reconstruction.colmap_3dgs_pipeline import GaussianCloud


def voxelize_gaussians(
    cloud: GaussianCloud,
    voxel_size_m: float = 0.10,
) -> GaussianCloud:
    """0.1 m voxelization retaining the highest-opacity representative 3DGS primitive.

    Preserves exact per-primitive attributes (mu_i, s_i, q_i, alpha_i, sh_dc_i, label_i).
    """
    if len(cloud) == 0:
        return cloud
    if voxel_size_m <= 0:
        raise ValueError(f"voxel_size_m must be > 0, got {voxel_size_m}")

    xyz_min = cloud.xyz.min(axis=0, keepdims=True)
    grid = np.floor((cloud.xyz - xyz_min) / float(voxel_size_m)).astype(np.int64)

    # Sort primarily by voxel (gx, gy, gz) and break ties by descending opacity
    order = np.lexsort((-cloud.opacity, grid[:, 2], grid[:, 1], grid[:, 0]))
    grid_sorted = grid[order]
    is_first = np.empty(len(order), dtype=bool)
    is_first[0] = True
    is_first[1:] = np.any(grid_sorted[1:] != grid_sorted[:-1], axis=1)
    rep_indices = order[is_first]
    return cloud.subset(rep_indices)


def spherical_crop_cloud(
    cloud: GaussianCloud,
    max_points: int = 25600,
    center: np.ndarray | None = None,
    seed: int = 42,
) -> GaussianCloud:
    """Extract a spherical crop capped at `max_points` points (Section 3.5)."""
    n = len(cloud)
    if n <= max_points:
        return cloud

    rng = np.random.default_rng(seed)
    if center is None:
        anchor_idx = int(rng.integers(0, n))
        center_pt = cloud.xyz[anchor_idx]
    else:
        center_pt = np.asarray(center, dtype=np.float32).reshape(3)

    d2 = np.sum((cloud.xyz - center_pt[None, :]) ** 2, axis=1)
    keep = np.argpartition(d2, max_points - 1)[:max_points]
    return cloud.subset(keep)


def _part1by2_int64(n: torch.Tensor) -> torch.Tensor:
    """Spread lower 20 bits of integer tensor so 2 zero bits sit between each bit."""
    x = n.to(torch.int64) & 0xFFFFF  # 20 bits per axis -> 60 bits total (< 2^62)
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8)) & 0x100F00F00F00F00F
    x = (x | (x << 4)) & 0x10C30C30C30C30C3
    x = (x | (x << 2)) & 0x1249249249249249
    return x


def morton3d_encode(grid_coords: torch.Tensor) -> torch.Tensor:
    """Vectorized 3D Morton (Z-order) encoding for non-negative integer coordinates (..., 3)."""
    coords = grid_coords.to(torch.int64).clamp_min(0)
    x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    return (_part1by2_int64(x) << 2) | (_part1by2_int64(y) << 1) | _part1by2_int64(z)


def hilbert3d_encode(grid_coords: torch.Tensor, bits: int = 16) -> torch.Tensor:
    """Vectorized 3D Hilbert curve encoding via Skilling's transform.

    Produces bijective 1D indices on [0, 2^bits)^3 preserving spatial locality.
    """
    if not (1 <= bits <= 20):
        raise ValueError(f"bits must be in [1, 20] for int64 safety, got {bits}.")
    max_val = (1 << bits) - 1
    coords = grid_coords.to(torch.int64).clamp(0, max_val).clone()
    x0 = coords[..., 0]
    x1 = coords[..., 1]
    x2 = coords[..., 2]

    m = 1 << (bits - 1)
    q = m
    while q > 1:
        p = q - 1
        # Dimension 0
        mask0 = (x0 & q) != 0
        x0 = torch.where(mask0, x0 ^ p, x0)
        # Dimension 1
        mask1 = (x1 & q) != 0
        t1 = (x0 ^ x1) & p
        x0 = torch.where(mask1, x0 ^ p, x0 ^ t1)
        x1 = torch.where(mask1, x1, x1 ^ t1)
        # Dimension 2
        mask2 = (x2 & q) != 0
        t2 = (x0 ^ x2) & p
        x0 = torch.where(mask2, x0 ^ p, x0 ^ t2)
        x2 = torch.where(mask2, x2, x2 ^ t2)
        q >>= 1

    # Gray encode across axes
    x1 = x1 ^ x0
    x2 = x2 ^ x1

    t = torch.zeros_like(x0)
    q = m
    while q > 1:
        t = torch.where((x2 & q) != 0, t ^ (q - 1), t)
        q >>= 1

    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t

    # Interleave transposed bits from MSB to LSB into a 1D Hilbert index
    h = torch.zeros_like(x0)
    for b in range(bits - 1, -1, -1):
        b0 = (x0 >> b) & 1
        b1 = (x1 >> b) & 1
        b2 = (x2 >> b) & 1
        h = (h << 3) | (b0 << 2) | (b1 << 1) | b2
    return h


def serialize_points(
    xyz: torch.Tensor,
    order: str = "z",
    voxel_size_m: float = 0.10,
    hilbert_bits: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map 3D coordinates (..., N, 3) to 1D space-filling curve sorting indices.

    Supported orders: "z", "z-trans", "hilbert", "hilbert-trans".

    Returns:
        Tuple (sort_idx, inv_idx) along dim=-2 such that:
          sorted_xyz = xyz.gather(..., sort_idx)
          restored   = sorted_xyz.gather(..., inv_idx)
    """
    pts = xyz.float()
    mins = pts.amin(dim=-2, keepdim=True)
    grid = torch.floor((pts - mins) / float(voxel_size_m)).to(torch.int64)

    if order == "z":
        codes = morton3d_encode(grid)
    elif order == "z-trans":
        codes = morton3d_encode(grid[..., [1, 0, 2]])
    elif order == "hilbert":
        codes = hilbert3d_encode(grid, bits=hilbert_bits)
    elif order == "hilbert-trans":
        codes = hilbert3d_encode(grid[..., [1, 0, 2]], bits=hilbert_bits)
    else:
        raise ValueError(
            f"Unknown serialization order '{order}'. Choose from z, z-trans, hilbert, hilbert-trans."
        )

    sort_idx = torch.argsort(codes, dim=-1, stable=True)
    inv_idx = torch.argsort(sort_idx, dim=-1)
    return sort_idx, inv_idx
