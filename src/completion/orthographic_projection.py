"""Orthographic projection & 3-channel RGB palette codec (Section 3.4.1 & 3.4.2).

Projects 6-class 3DGS primitives along gravity onto a 512x512x4 mutually exclusive
occupancy grid with strict overwrite priority: Joint > Column > Beam > Background
(isolating load-bearing structures from Floor slabs and parked Vehicles).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

# Channel order: 0=Background, 1=Column, 2=Beam, 3=Joint
# Matches Graphical Abstract F01 legend: Black=Bg, Blue=Col, Green=Bm, Red=Jt
DEFAULT_PALETTE_RGB = np.array(
    [
        [0, 0, 0],        # 0: Background
        [0, 0, 255],      # 1: Column
        [0, 255, 0],      # 2: Beam
        [255, 0, 0],      # 3: Joint
    ],
    dtype=np.float32,
)

_NAME_TO_2D_ID = {
    "Background": 0,
    "Column": 1,
    "Beam": 2,
    "Joint": 3,
}

# Mapping from 3D 6-class indices (0:Bg, 1:Fl, 2:Veh, 3:Bm, 4:Col, 5:Jt) -> 2D 4-class
_3D_TO_2D_ID = {
    0: 0,  # Background -> Background
    1: 0,  # Floor -> Background (discarded from structural targets)
    2: 0,  # Vehicle -> Background (discarded from structural targets)
    3: 2,  # Beam -> Beam
    4: 1,  # Column -> Column
    5: 3,  # Joint -> Joint
}


def project_3d_semantics_to_2d(
    xyz: np.ndarray,
    labels_3d: np.ndarray,
    map_size: int = 512,
    resolution_m_per_px: float = 0.05,
    center_xy: tuple[float, float] | None = None,
    priority: Sequence[str] = ("Joint", "Column", "Beam", "Background"),
    splat_radius_px: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Gravity-aligned orthographic projection onto mutually exclusive HxWx4 grid.

    Args:
        xyz: 3D Gaussian centers (N, 3).
        labels_3d: Six-class labels (N,) in {0..5}.
        map_size: Output square map dimension H = W (default 512).
        resolution_m_per_px: Metric pixel spacing (default 0.05 m/px -> 25.6 m FOV).
        center_xy: Optional metric (cx, cy) map center; defaults to cloud bounding-box center.
        priority: Descending overwrite priority (default Joint > Column > Beam > Background).
        splat_radius_px: Optional pixel dilation radius during rasterization (default 0).

    Returns:
        Tuple (class_map, one_hot_4ch):
          - class_map: int64 array of shape (map_size, map_size) with values in {0..3}.
          - one_hot_4ch: float32 array of shape (map_size, map_size, 4), mutually exclusive.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    lbls = np.asarray(labels_3d, dtype=np.int64).reshape(-1)
    if pts.shape[0] != lbls.shape[0]:
        raise ValueError("xyz and labels_3d must have the same length.")

    if center_xy is None:
        if len(pts) > 0:
            cx = 0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max()))
            cy = 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max()))
        else:
            cx, cy = 0.0, 0.0
    else:
        cx, cy = float(center_xy[0]), float(center_xy[1])

    half_fov = 0.5 * map_size * resolution_m_per_px
    x_min = cx - half_fov
    y_max = cy + half_fov  # top-left image coordinate: row 0 is max Y (north/top)

    col_idx = np.floor((pts[:, 0] - x_min) / resolution_m_per_px).astype(np.int64)
    row_idx = np.floor((y_max - pts[:, 1]) / resolution_m_per_px).astype(np.int64)
    in_bounds = (col_idx >= 0) & (col_idx < map_size) & (row_idx >= 0) & (row_idx < map_size)

    # Map 3D classes to 2D structural IDs
    mapped_2d = np.zeros_like(lbls)
    for k3, k2 in _3D_TO_2D_ID.items():
        mapped_2d[lbls == k3] = k2

    class_map = np.zeros((map_size, map_size), dtype=np.int64)

    # Write from lowest priority to highest priority so highest priority strictly wins
    offsets = [(0, 0)]
    if splat_radius_px > 0:
        offsets = [
            (dy, dx)
            for dy in range(-splat_radius_px, splat_radius_px + 1)
            for dx in range(-splat_radius_px, splat_radius_px + 1)
            if dy * dy + dx * dx <= splat_radius_px * splat_radius_px
        ]

    for cls_name in reversed(list(priority)):
        cls_id = _NAME_TO_2D_ID[cls_name]
        if cls_id == 0:
            # Background is default base layer; transient floor/vehicle never overwrite structure
            continue
        mask = in_bounds & (mapped_2d == cls_id)
        if not np.any(mask):
            continue
        rs = row_idx[mask]
        cs = col_idx[mask]
        for dy, dx in offsets:
            r_off = rs + dy
            c_off = cs + dx
            valid = (r_off >= 0) & (r_off < map_size) & (c_off >= 0) & (c_off < map_size)
            class_map[r_off[valid], c_off[valid]] = cls_id

    one_hot = np.eye(4, dtype=np.float32)[class_map]
    return class_map, one_hot


def encode_classes_to_rgb(
    map_or_onehot: np.ndarray | torch.Tensor,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> torch.Tensor:
    """Encode 2D class indices (B, H, W) or 4-channel probabilities (B, 4, H, W) into 3ch RGB.

    Returns tensor of shape (B, 3, H, W) normalized to `value_range` (default [-1, 1] for VAE).
    """
    t = torch.as_tensor(map_or_onehot)
    palette = torch.tensor(DEFAULT_PALETTE_RGB / 255.0, dtype=torch.float32, device=t.device)
    lo, hi = value_range
    palette_scaled = lo + (hi - lo) * palette  # (4, 3)

    if t.dim() == 2:
        t = t.unsqueeze(0)

    if t.dim() == 3:
        # Class index map (B, H, W)
        one_hot = F.one_hot(t.long(), num_classes=4).float()  # (B, H, W, 4)
        rgb = torch.matmul(one_hot, palette_scaled)  # (B, H, W, 3)
        return rgb.permute(0, 3, 1, 2).contiguous()
    elif t.dim() == 4:
        if t.shape[1] == 4:
            # (B, 4, H, W)
            probs = t.float().permute(0, 2, 3, 1)  # (B, H, W, 4)
        elif t.shape[-1] == 4:
            # (B, H, W, 4)
            probs = t.float()
        else:
            raise ValueError(f"Expected 4 channels, got shape {tuple(t.shape)}.")
        rgb = torch.matmul(probs, palette_scaled)
        return rgb.permute(0, 3, 1, 2).contiguous()
    else:
        raise ValueError(f"Unsupported tensor rank {t.dim()} for encode_classes_to_rgb.")


def decode_rgb_to_classes(
    rgb: torch.Tensor | np.ndarray,
    value_range: tuple[float, float] = (-1.0, 1.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode continuous 3-channel RGB (B, 3, H, W) back to discrete 4-class map & one-hot.

    Returns:
        Tuple (class_idx (B, H, W), one_hot (B, 4, H, W)).
    """
    t = torch.as_tensor(rgb, dtype=torch.float32)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    if t.shape[1] != 3 and t.shape[-1] == 3:
        t = t.permute(0, 3, 1, 2)

    palette = torch.tensor(DEFAULT_PALETTE_RGB / 255.0, dtype=torch.float32, device=t.device)
    lo, hi = value_range
    palette_scaled = lo + (hi - lo) * palette  # (4, 3)

    # Squared Euclidean distance to each palette color
    # t: (B, 3, H, W) -> (B, H, W, 1, 3)
    diff = t.permute(0, 2, 3, 1).unsqueeze(-2) - palette_scaled.view(1, 1, 1, 4, 3)
    dist2 = (diff * diff).sum(dim=-1)  # (B, H, W, 4)
    cls_idx = dist2.argmin(dim=-1)  # (B, H, W)
    one_hot = F.one_hot(cls_idx, num_classes=4).permute(0, 3, 1, 2).float()
    return cls_idx, one_hot


def augment_floorplan_pair(
    x_map: np.ndarray,
    y_map: np.ndarray,
    seed: int | None = None,
    num_occlusions: int = 3,
    min_occ_frac: float = 0.06,
    max_occ_frac: float = 0.18,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply `random_crop_flip_rotation_occlusion` augmentation matching default_config.yaml."""
    rng = np.random.default_rng(seed)
    x = np.array(x_map, copy=True)
    y = np.array(y_map, copy=True)

    # Random flips
    if rng.random() < 0.5:
        x = np.fliplr(x).copy()
        y = np.fliplr(y).copy()
    if rng.random() < 0.5:
        x = np.flipud(x).copy()
        y = np.flipud(y).copy()

    # Random 90-degree orthogonal rotation or oblique rotation (nearest-neighbor preserves discrete classes)
    if rng.random() < 0.5:
        k_rot = int(rng.integers(0, 4))
        if k_rot > 0:
            x = np.rot90(x, k=k_rot).copy()
            y = np.rot90(y, k=k_rot).copy()
    else:
        from scipy.ndimage import rotate as nd_rotate
        angle = float(rng.uniform(-15.0, 15.0))
        x = nd_rotate(x, angle, axes=(0, 1), reshape=False, order=0, mode="nearest")
        y = nd_rotate(y, angle, axes=(0, 1), reshape=False, order=0, mode="nearest")

    # Random crop + nearest-neighbor resize back to (H, W) preserving discrete structural channels
    h, w = x.shape[:2]
    if rng.random() < 0.5 and min(h, w) >= 32:
        from scipy.ndimage import zoom as nd_zoom
        frac = float(rng.uniform(0.82, 0.96))
        ch, cw = max(16, int(round(h * frac))), max(16, int(round(w * frac)))
        r0_c = int(rng.integers(0, max(1, h - ch + 1)))
        c0_c = int(rng.integers(0, max(1, w - cw + 1)))
        xc = x[r0_c : r0_c + ch, c0_c : c0_c + cw]
        yc = y[r0_c : r0_c + ch, c0_c : c0_c + cw]
        factors = (h / ch, w / cw) if x.ndim == 2 else (h / ch, w / cw, 1.0)
        x = nd_zoom(xc, factors, order=0)[:h, :w]
        y = nd_zoom(yc, factors, order=0)[:h, :w]

    # Random synthetic occlusion blocks on input x only (leaving y intact)
    for _ in range(num_occlusions):
        oh = max(4, int(round(rng.uniform(min_occ_frac, max_occ_frac) * h)))
        ow = max(4, int(round(rng.uniform(min_occ_frac, max_occ_frac) * w)))
        r0 = int(rng.integers(0, max(1, h - oh)))
        c0 = int(rng.integers(0, max(1, w - ow)))
        if x.ndim == 2:
            x[r0 : r0 + oh, c0 : c0 + ow] = 0
        else:
            x[r0 : r0 + oh, c0 : c0 + ow, :] = 0.0
            x[r0 : r0 + oh, c0 : c0 + ow, 0] = 1.0

    return x, y
