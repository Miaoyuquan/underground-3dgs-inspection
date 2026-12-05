"""Hierarchical Adaptive Ray-Cast Planning (HARP) implementing Eqs. (8)-(12).

Supports 2x2 factorial ablation configurations (Section 5.4.2 & Table 7):
  - H0: Traditional Greedy Heuristic (enable_stage1=False, enable_stage2=False)
  - H1: + Stage I (Planarization & Stitching, Fixed Offset W_fixed)
  - H2: + Stage II (Global Chain-Family Ordering & Adaptive Ray Cast on Unplanarized Graph)
  - H3: Full HARP (enable_stage1=True, enable_stage2=True)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from src import load_config


@dataclass
class PlanResult:
    """Output container for component-separated beam and column trajectories."""

    variant: str
    beam_sweeps: list[np.ndarray]          # Each array (K_i, 2) in (x, y) pixel coords
    beam_transit_links: list[np.ndarray]   # Dashed intra-class transit segments (2, 2)
    column_orbits: list[np.ndarray]        # Closed perimeter orbits (M_j, 2), first == last
    beam_edges_raw: list[tuple[int, int]] = field(default_factory=list)
    beam_edges_final: list[tuple[int, int]] = field(default_factory=list)
    vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    chains_ordered: list[np.ndarray] = field(default_factory=list)


def orientation_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Signed 2D orientation o(a, b, c) = (b_x - a_x)(c_y - a_y) - (b_y - a_y)(c_x - a_x)."""
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def edges_strictly_cross(
    va: np.ndarray,
    vb: np.ndarray,
    vc: np.ndarray,
    vd: np.ndarray,
) -> bool:
    """Eq. (9): Strict non-endpoint segment crossing indicator I(e1, e2).

    Exempts shared endpoints and collinear T-junctions via strict < 0 inequality.
    """
    o1 = orientation_2d(va, vc, vd)
    o2 = orientation_2d(vb, vc, vd)
    o3 = orientation_2d(va, vb, vc)
    o4 = orientation_2d(va, vb, vd)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def _morphological_skeleton(mask: np.ndarray) -> np.ndarray:
    """Pure-SciPy Zhang-Suen / iterative thinning returning 1-pixel binary skeleton."""
    img = (mask > 0).astype(np.uint8)
    if not np.any(img):
        return img
    # Zhang-Suen thinning on bounding box for speed
    ys, xs = np.where(img > 0)
    y0, y1 = max(0, int(ys.min()) - 1), min(img.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(img.shape[1], int(xs.max()) + 2)
    sub = img[y0:y1, x0:x1].copy()

    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = sub[:-2, 1:-1]
            p3 = sub[:-2, 2:]
            p4 = sub[1:-1, 2:]
            p5 = sub[2:, 2:]
            p6 = sub[2:, 1:-1]
            p7 = sub[2:, :-2]
            p8 = sub[1:-1, :-2]
            p9 = sub[:-2, :-2]
            center = sub[1:-1, 1:-1]

            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0

            delete = (center == 1) & (nb >= 2) & (nb <= 6) & (transitions == 1) & cond3 & cond4
            if np.any(delete):
                sub[1:-1, 1:-1][delete] = 0
                changed = True

    out = np.zeros_like(img)
    out[y0:y1, x0:x1] = sub
    return out


def _prune_skeleton_spurs(skel: np.ndarray, min_branch_len: int = 14) -> np.ndarray:
    """Iteratively peel short degree-1 staircase spurs from binary skeleton."""
    cleaned = skel.copy()
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)
    # Peel up to min_branch_len steps, then restore only tips that did not hit a junction
    # Simpler & exact: remove all degree>=3 junction pixels temporarily, keep branch components
    # of length >= min_branch_len OR touching >=2 distinct junctions, then restore junctions.
    deg = ndimage.convolve(cleaned.astype(np.int32), kernel, mode="constant", cval=0)
    junc_mask = (cleaned > 0) & (deg >= 3)
    branches_only = (cleaned > 0) & (~junc_mask)
    lbl, num_b = ndimage.label(branches_only, structure=np.ones((3, 3), dtype=np.int32))
    if num_b > 0:
        dilated_junc = ndimage.binary_dilation(junc_mask, structure=np.ones((3, 3), dtype=bool))
        for bid in range(1, num_b + 1):
            comp = lbl == bid
            area = int(np.sum(comp))
            # Check how many distinct junction components this branch touches
            touch_j = junc_mask & ndimage.binary_dilation(comp, structure=np.ones((3, 3), dtype=bool))
            _, n_touch = ndimage.label(touch_j, structure=np.ones((3, 3), dtype=np.int32))
            if area < min_branch_len and n_touch <= 1:
                cleaned[comp] = 0
    return cleaned


def extract_candidate_vertices(
    m_beam: np.ndarray,
    m_joint: np.ndarray,
    min_joint_area: int = 4,
    joint_tip_suppression_px: float = 22.0,
    merge_radius_px: float = 10.0,
) -> np.ndarray:
    """Extract Stage I candidate vertices V from joints, intersections, and beam ends."""
    joint_verts: list[np.ndarray] = []

    # 1. Joint centroids
    labeled_j, num_j = ndimage.label(m_joint > 0, structure=np.ones((3, 3), dtype=np.int32))
    for comp_id in range(1, num_j + 1):
        ys, xs = np.where(labeled_j == comp_id)
        if len(ys) >= min_joint_area:
            joint_verts.append(np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64))

    verts: list[np.ndarray] = list(joint_verts)

    # 2. Spur-cleaned skeleton endpoints (long overhangs/broken ends beyond d_ext reach)
    m_solid = (m_beam > 0) | (m_joint > 0)
    skel = _prune_skeleton_spurs(_morphological_skeleton(m_solid), min_branch_len=14)
    if np.any(skel):
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)
        deg = ndimage.convolve(skel.astype(np.int32), kernel, mode="constant", cval=0)
        tips_mask = (skel > 0) & (deg == 1)
        labeled_t, num_t = ndimage.label(tips_mask, structure=np.ones((3, 3), dtype=np.int32))
        for comp_id in range(1, num_t + 1):
            ys, xs = np.where(labeled_t == comp_id)
            pt = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
            if joint_verts and min(float(np.linalg.norm(pt - jv)) for jv in joint_verts) <= joint_tip_suppression_px:
                continue
            if not verts or min(float(np.linalg.norm(pt - v)) for v in verts) > merge_radius_px:
                verts.append(pt)

        # Check genuine non-joint T/X junctions (must have >=3 incident branches >= 14 px)
        junc_mask = (skel > 0) & (deg >= 3)
        labeled_n, num_n = ndimage.label(junc_mask, structure=np.ones((3, 3), dtype=np.int32))
        for comp_id in range(1, num_n + 1):
            comp = labeled_n == comp_id
            ys, xs = np.where(comp)
            pt = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
            if joint_verts and min(float(np.linalg.norm(pt - jv)) for jv in joint_verts) <= joint_tip_suppression_px:
                continue
            if verts and min(float(np.linalg.norm(pt - v)) for v in verts) <= merge_radius_px:
                continue
            r_in, r_out = 5, 16
            y0, y1 = max(0, int(pt[1]) - r_out), min(skel.shape[0], int(pt[1]) + r_out + 1)
            x0, x1 = max(0, int(pt[0]) - r_out), min(skel.shape[1], int(pt[0]) + r_out + 1)
            sub_y, sub_x = np.ogrid[y0:y1, x0:x1]
            dist2 = (sub_x - pt[0]) ** 2 + (sub_y - pt[1]) ** 2
            ring = (skel[y0:y1, x0:x1] > 0) & (dist2 >= r_in * r_in) & (dist2 <= r_out * r_out)
            _, n_arms = ndimage.label(ring, structure=np.ones((3, 3), dtype=np.int32))
            if n_arms >= 3:
                verts.append(pt)

    if not verts:
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack(verts, axis=0)


def compute_edge_beam_consistency(
    vi: np.ndarray,
    vj: np.ndarray,
    m_beam: np.ndarray,
    k_samples: int = 20,
) -> float:
    """Eq. (8): Symmetric strictly interior beam-mask consistency score S(e_ij).

    Queries K strictly interior points xi_k = v_i + k/(K+1)*(v_j - v_i) at nearest cell
    of binary beam mask M_beam, guaranteeing S(e_ij) == S(e_ji).
    """
    h, w = m_beam.shape
    t = np.arange(1, k_samples + 1, dtype=np.float64) / float(k_samples + 1)
    pts = vi[None, :] + t[:, None] * (vj - vi)[None, :]  # (K, 2) in (x, y)
    xs = np.clip(np.rint(pts[:, 0]).astype(np.int64), 0, w - 1)
    ys = np.clip(np.rint(pts[:, 1]).astype(np.int64), 0, h - 1)
    vals = (m_beam[ys, xs] > 0).astype(np.float64)
    return float(vals.mean())


def extract_candidate_edges(
    vertices: np.ndarray,
    m_beam: np.ndarray,
    tau: float = 0.80,
    k_samples: int = 20,
    max_dist_px: float | None = None,
) -> list[tuple[int, int]]:
    """Build undirected edge list satisfying Eq. (8) S(e_ij) >= tau (and optional max_dist)."""
    n = len(vertices)
    edges: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(vertices[j] - vertices[i]))
            if dist < 1e-6:
                continue
            if max_dist_px is not None and dist >= max_dist_px:
                continue
            score = compute_edge_beam_consistency(vertices[i], vertices[j], m_beam, k_samples=k_samples)
            if score >= tau:
                edges.append((i, j))
    return edges


def planarize_edges(
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
    collinear_tol_px: float = 10.0,
) -> list[tuple[int, int]]:
    """Eq. (9): Prune overlapping collinear chords and greedily eliminate crossings."""
    if not edges:
        return []

    edge_set = {(min(a, b), max(a, b)) for a, b in edges if a != b}
    edge_list = sorted(edge_set)

    # 1. Prune overlapping collinear chords ONLY when both split sub-edges exist in edge_set
    # (preserves global graph connectivity while removing redundant multi-bay chords)
    keep_mask = [True] * len(edge_list)
    for idx, (i, j) in enumerate(edge_list):
        vi, vj = vertices[i], vertices[j]
        vec = vj - vi
        len2 = float(np.dot(vec, vec))
        if len2 < 1e-6:
            keep_mask[idx] = False
            continue
        length = math.sqrt(len2)
        u = vec / length
        tol = max(collinear_tol_px, 0.04 * length)
        for k in range(len(vertices)):
            if k == i or k == j:
                continue
            e_ik = (min(i, k), max(i, k))
            e_kj = (min(k, j), max(k, j))
            if e_ik not in edge_set or e_kj not in edge_set:
                continue
            rel = vertices[k] - vi
            proj = float(np.dot(rel, u)) / length
            if 0.05 < proj < 0.95:
                perp = abs(float(u[0] * rel[1] - u[1] * rel[0]))
                if perp <= tol:
                    keep_mask[idx] = False
                    break

    active = [e for e, keep in zip(edge_list, keep_mask) if keep]
    m = len(active)
    if m <= 1:
        return active

    # 2. Build crossing conflict graph via Eq. (9) and greedily prune highest-conflict edge
    conflicts: list[set[int]] = [set() for _ in range(m)]
    lengths = [float(np.linalg.norm(vertices[b] - vertices[a])) for a, b in active]
    for idx_a in range(m):
        a, b = active[idx_a]
        va, vb = vertices[a], vertices[b]
        for idx_b in range(idx_a + 1, m):
            c, d = active[idx_b]
            if a == c or a == d or b == c or b == d:
                continue
            if edges_strictly_cross(va, vb, vertices[c], vertices[d]):
                conflicts[idx_a].add(idx_b)
                conflicts[idx_b].add(idx_a)

    alive = set(range(m))
    while True:
        worst_idx = -1
        worst_key = (0, -1.0)
        for idx in alive:
            deg = len(conflicts[idx])
            if deg > 0:
                key = (deg, lengths[idx])
                if key > worst_key:
                    worst_key = key
                    worst_idx = idx
        if worst_idx == -1:
            break
        alive.remove(worst_idx)
        for nbr in list(conflicts[worst_idx]):
            conflicts[nbr].discard(worst_idx)
        conflicts[worst_idx].clear()

    return [active[idx] for idx in sorted(alive)]


def _orient_edge_to_family(va: np.ndarray, vb: np.ndarray) -> tuple[str, np.ndarray]:
    dx = abs(float(vb[0] - va[0]))
    dy = abs(float(vb[1] - va[1]))
    if dx >= dy:
        # Horizontal: left-to-right (x_head <= x_tail)
        if va[0] < vb[0] or (va[0] == vb[0] and va[1] <= vb[1]):
            return "H", np.stack([va, vb], axis=0)
        return "H", np.stack([vb, va], axis=0)
    else:
        # Vertical: top-to-bottom (y_head <= y_tail)
        if va[1] < vb[1] or (va[1] == vb[1] and va[0] <= vb[0]):
            return "V", np.stack([va, vb], axis=0)
        return "V", np.stack([vb, va], axis=0)


def _stitch_family(
    chains: list[np.ndarray],
    axis: int,
    delta_overlap_px: float,
    delta_lateral_max_px: float,
    d_max_px: float,
) -> list[np.ndarray]:
    """Iterative Eq. (10) stitching for one directional family (axis=0 H, axis=1 V)."""
    work = [c.copy() for c in chains]
    other = 1 - axis

    while len(work) > 1:
        best_pair: tuple[int, int] | None = None
        best_dist = float("inf")
        n = len(work)

        for i in range(n):
            p_tail_i = work[i][-1]
            for j in range(n):
                if i == j:
                    continue
                p_head_j = work[j][0]
                axial_gap = float(p_head_j[axis] - p_tail_i[axis])
                lateral_off = abs(float(p_head_j[other] - p_tail_i[other]))
                euclid = float(np.linalg.norm(p_head_j - p_tail_i))

                if (
                    axial_gap > -delta_overlap_px
                    and lateral_off < delta_lateral_max_px
                    and euclid < d_max_px
                ):
                    if euclid < best_dist:
                        best_dist = euclid
                        best_pair = (i, j)

        if best_pair is None:
            break

        i_star, j_star = best_pair
        if best_dist < 1e-6:
            merged = np.concatenate([work[i_star], work[j_star][1:]], axis=0)
        else:
            merged = np.concatenate([work[i_star], work[j_star]], axis=0)

        hi, lo = max(i_star, j_star), min(i_star, j_star)
        work.pop(hi)
        work.pop(lo)
        work.append(merged)

    return work


def stitch_directional_fragments(
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
    delta_overlap_px: float = 8.0,
    delta_y_max_px: float = 12.0,
    d_max_px: float = 80.0,
    enable_stitching: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Partition edges into H/V families and optionally stitch via Eq. (10)."""
    h_chains: list[np.ndarray] = []
    v_chains: list[np.ndarray] = []
    for a, b in edges:
        fam, pts = _orient_edge_to_family(vertices[a], vertices[b])
        if fam == "H":
            h_chains.append(pts)
        else:
            v_chains.append(pts)

    if enable_stitching:
        h_chains = _stitch_family(h_chains, axis=0, delta_overlap_px=delta_overlap_px, delta_lateral_max_px=delta_y_max_px, d_max_px=d_max_px)
        v_chains = _stitch_family(v_chains, axis=1, delta_overlap_px=delta_overlap_px, delta_lateral_max_px=delta_y_max_px, d_max_px=d_max_px)

    return h_chains, v_chains


def cast_contiguous_ray(
    m_solid: np.ndarray,
    origin_xy: np.ndarray,
    direction_xy: np.ndarray,
    s_max_px: float,
    step_px: float = 0.5,
) -> float:
    """Eq. (11): Contiguous ray-casting on M_solid capped at s_max_px.

    Returns sup({0} U {s >= 0 | forall r in [0, s], M_solid(origin + r*dir) == 1}),
    strictly bounded by `s_max_px` to prevent divergence along crossing orthogonal beams.
    """
    h, w = m_solid.shape
    norm = float(np.linalg.norm(direction_xy))
    if norm < 1e-12:
        return 0.0
    u = direction_xy / norm

    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    ix0, iy0 = int(round(ox)), int(round(oy))
    if not (0 <= ix0 < w and 0 <= iy0 < h) or m_solid[iy0, ix0] == 0:
        return 0.0

    last_valid = 0.0
    n_steps = int(math.floor(s_max_px / step_px))
    for k in range(1, n_steps + 1):
        r = min(float(k) * step_px, s_max_px)
        px = int(round(ox + r * u[0]))
        py = int(round(oy + r * u[1]))
        if not (0 <= px < w and 0 <= py < h) or m_solid[py, px] == 0:
            return last_valid
        last_valid = r
    return min(last_valid, s_max_px)


def _resample_polyline(poly: np.ndarray, step_px: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly resample polyline vertices and return (points, unit_tangents)."""
    pts_list: list[np.ndarray] = []
    tan_list: list[np.ndarray] = []
    for idx in range(len(poly) - 1):
        p0, p1 = poly[idx], poly[idx + 1]
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-6:
            continue
        u = seg / seg_len
        n_sub = max(2, int(math.ceil(seg_len / step_px)) + 1)
        ts = np.linspace(0.0, 1.0, n_sub)
        if idx > 0:
            ts = ts[1:]
        for t in ts:
            pts_list.append(p0 + t * seg)
            tan_list.append(u)
    if not pts_list:
        return poly.copy(), np.tile(np.array([1.0, 0.0]), (len(poly), 1))
    return np.stack(pts_list, axis=0), np.stack(tan_list, axis=0)


def _interpolate_zero_fallbacks(dists: np.ndarray, fallback_val: float = 4.0) -> np.ndarray:
    """Smoothly interpolate across stitched zero-fallback inter-segment spans (Sec. 3.4.3)."""
    out = dists.copy()
    valid = out > 0.0
    if not np.any(valid):
        return np.full_like(out, fallback_val)
    if np.all(valid):
        return out
    idx_all = np.arange(len(out))
    out[~valid] = np.interp(idx_all[~valid], idx_all[valid], out[valid])
    return out


def _suppress_crossing_spikes(dists: np.ndarray, s_max: float, half_win: int = 6) -> np.ndarray:
    """Suppress localized orthogonal-beam crossing flares while preserving true wide girders."""
    n = len(dists)
    if n < 5:
        return dists
    out = dists.copy()
    is_near_cap = dists >= 0.85 * s_max
    for k in range(n):
        lo = max(0, k - half_win)
        hi = min(n, k + half_win + 1)
        win = dists[lo:hi]
        win_noncap = win[~is_near_cap[lo:hi]]
        if len(win_noncap) >= 3:
            baseline = float(np.median(win_noncap))
            if out[k] > baseline + 3.0:
                out[k] = baseline + 2.0
    return out


def _build_adaptive_boustrophedon_sweep(
    poly: np.ndarray,
    m_solid: np.ndarray,
    s_max_lateral_px: float = 18.0,
    s_max_axial_px: float = 24.0,
    sample_step_px: float = 3.0,
    allow_start_ext: bool = True,
    allow_end_ext: bool = True,
) -> np.ndarray:
    """Eqs. (11)-(12): Adaptive ray-cast U-shaped boustrophedon sweep for one chain."""
    pts, tangents = _resample_polyline(poly, step_px=sample_step_px)

    # Axial end extensions Eq. (11) at exposed chain boundaries
    d_ext_start = (
        cast_contiguous_ray(m_solid, pts[0], -tangents[0], s_max_px=s_max_axial_px)
        if allow_start_ext
        else 0.0
    )
    d_ext_end = (
        cast_contiguous_ray(m_solid, pts[-1], tangents[-1], s_max_px=s_max_axial_px)
        if allow_end_ext
        else 0.0
    )

    # Extend polyline ends slightly inside M_solid
    extra_pts: list[np.ndarray] = []
    extra_tan: list[np.ndarray] = []
    if d_ext_start > 1.0:
        n_ex = max(1, int(round(d_ext_start / sample_step_px)))
        for s in np.linspace(d_ext_start, sample_step_px, n_ex):
            extra_pts.append(pts[0] - s * tangents[0])
            extra_tan.append(tangents[0])
    pts_full = np.concatenate([np.stack(extra_pts), pts], axis=0) if extra_pts else pts
    tan_full = np.concatenate([np.stack(extra_tan), tangents], axis=0) if extra_tan else tangents

    if d_ext_end > 1.0:
        n_ex = max(1, int(round(d_ext_end / sample_step_px)))
        end_pts = [pts[-1] + s * tangents[-1] for s in np.linspace(sample_step_px, d_ext_end, n_ex)]
        end_tan = [tangents[-1]] * len(end_pts)
        pts_full = np.concatenate([pts_full, np.stack(end_pts)], axis=0)
        tan_full = np.concatenate([tan_full, np.stack(end_tan)], axis=0)

    # Normal ray casting d_offset^{+/-}
    normals = np.stack([-tan_full[:, 1], tan_full[:, 0]], axis=-1)
    d_plus = np.empty(len(pts_full), dtype=np.float64)
    d_minus = np.empty(len(pts_full), dtype=np.float64)

    for k in range(len(pts_full)):
        d_plus[k] = cast_contiguous_ray(m_solid, pts_full[k], normals[k], s_max_px=s_max_lateral_px)
        d_minus[k] = cast_contiguous_ray(m_solid, pts_full[k], -normals[k], s_max_px=s_max_lateral_px)

    d_plus = _interpolate_zero_fallbacks(d_plus, fallback_val=4.0)
    d_minus = _interpolate_zero_fallbacks(d_minus, fallback_val=4.0)

    d_plus = _suppress_crossing_spikes(d_plus, s_max=s_max_lateral_px)
    d_minus = _suppress_crossing_spikes(d_minus, s_max=s_max_lateral_px)

    p_fwd = pts_full + d_plus[:, None] * normals
    p_bwd = (pts_full - d_minus[:, None] * normals)[::-1]
    return np.concatenate([p_fwd, p_bwd], axis=0)


def _has_collinear_continuation(
    endpoint: np.ndarray,
    outward_dir: np.ndarray,
    vertices: np.ndarray,
    edges: Sequence[tuple[int, int]],
    pos_tol_px: float = 3.0,
    cos_thresh: float = 0.70,
) -> bool:
    """Check whether another graph edge continues outward from `endpoint` along `outward_dir`."""
    for a, b in edges:
        va, vb = vertices[a], vertices[b]
        if float(np.linalg.norm(va - endpoint)) <= pos_tol_px:
            other = vb - va
        elif float(np.linalg.norm(vb - endpoint)) <= pos_tol_px:
            other = va - vb
        else:
            continue
        norm = float(np.linalg.norm(other))
        if norm > 1e-6 and float(np.dot(other / norm, outward_dir)) >= cos_thresh:
            return True
    return False


def build_fixed_offset_sweep(
    poly: np.ndarray,
    w_fixed_px: float = 6.0,
    sample_step_px: float = 4.0,
) -> np.ndarray:
    """Fixed half-width boustrophedon sweep around centerline for H0 / H1 baselines."""
    pts, tangents = _resample_polyline(poly, step_px=sample_step_px)
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)
    p_fwd = pts + w_fixed_px * normals
    p_bwd = (pts - w_fixed_px * normals)[::-1]
    return np.concatenate([p_fwd, p_bwd], axis=0)


def _greedy_chain_order(chains: list[np.ndarray]) -> list[np.ndarray]:
    """Order chains via greedy nearest-neighbor endpoint hopping (no global B_h->B_v sort)."""
    if len(chains) <= 1:
        return list(chains)
    remaining = [c.copy() for c in chains]
    # Start from top-leftmost chain head
    start_idx = min(range(len(remaining)), key=lambda i: (remaining[i][0, 1], remaining[i][0, 0]))
    ordered = [remaining.pop(start_idx)]
    while remaining:
        # Boustrophedon sweep returns back to ch[0]
        cur_pos = ordered[-1][0]
        best_i = 0
        best_flip = False
        best_d = float("inf")
        for i, ch in enumerate(remaining):
            d_head = float(np.linalg.norm(ch[0] - cur_pos))
            d_tail = float(np.linalg.norm(ch[-1] - cur_pos))
            if d_head < best_d:
                best_d = d_head
                best_i = i
                best_flip = False
            if d_tail < best_d:
                best_d = d_tail
                best_i = i
                best_flip = True
        nxt = remaining.pop(best_i)
        if best_flip:
            nxt = nxt[::-1].copy()
        ordered.append(nxt)
    return ordered


def _connect_sweeps_with_transit(sweeps: list[np.ndarray]) -> list[np.ndarray]:
    links: list[np.ndarray] = []
    for i in range(len(sweeps) - 1):
        links.append(np.stack([sweeps[i][-1], sweeps[i + 1][0]], axis=0))
    return links


def plan_column_orbits(
    m_col: np.ndarray,
    standoff_px: float = 4.0,
    min_col_area: int = 4,
) -> list[np.ndarray]:
    """Generate separate closed perimeter inspection orbits around discrete vertical columns."""
    labeled, num_c = ndimage.label(m_col > 0, structure=np.ones((3, 3), dtype=np.int32))
    orbits: list[np.ndarray] = []

    comps: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for cid in range(1, num_c + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) < min_col_area:
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        comps.append((cy, cx, xs.astype(np.float64), ys.astype(np.float64)))

    # Deterministic spatial ordering top-to-bottom, left-to-right
    comps.sort(key=lambda item: (item[0], item[1]))

    for cy, cx, xs, ys in comps:
        pts = np.stack([xs, ys], axis=1)
        center = np.array([cx, cy], dtype=np.float64)
        # Pad slightly for degenerate thin columns
        if len(np.unique(xs)) < 2 or len(np.unique(ys)) < 2:
            x0, x1 = float(xs.min()) - standoff_px, float(xs.max()) + standoff_px
            y0, y1 = float(ys.min()) - standoff_px, float(ys.max()) + standoff_px
            orbit = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=np.float64)
        else:
            hull = ConvexHull(pts)
            hull_pts = pts[hull.vertices]
            dirs = hull_pts - center[None, :]
            norms = np.linalg.norm(dirs, axis=1, keepdims=True).clip(min=1e-6)
            expanded = hull_pts + standoff_px * (dirs / norms)
            orbit = np.concatenate([expanded, expanded[:1]], axis=0)
        orbits.append(orbit)

    return orbits


class HARPPlanner:
    """Hierarchical Adaptive Ray-Cast Planner with H0-H3 ablation switches."""

    def __init__(self, cfg: dict | None = None) -> None:
        plan_cfg = (cfg or load_config()).get("planning", {})
        self.tau = float(plan_cfg.get("beam_mask_tau", 0.80))
        self.k_samples = int(plan_cfg.get("edge_sample_K", 20))
        self.delta_overlap_px = float(plan_cfg.get("stitch_delta_overlap_px", 8.0))
        self.delta_y_max_px = float(plan_cfg.get("stitch_delta_y_max_px", 12.0))
        self.d_max_px = float(plan_cfg.get("stitch_d_max_px", 80.0))
        self.s_max_lateral_px = float(plan_cfg.get("raycast_lateral_cap_s_max_px", 18.0))
        self.s_max_axial_px = float(plan_cfg.get("raycast_axial_cap_px", 24.0))
        self.greedy_d_thresh_px = float(plan_cfg.get("greedy_d_thresh_px", 140.0))
        self.w_fixed_px = float(plan_cfg.get("greedy_fixed_half_width_px", 6.0))
        self.col_standoff_px = float(plan_cfg.get("column_orbit_standoff_px", 4.0))

    def plan(
        self,
        class_map: np.ndarray,
        enable_stage1: bool = True,
        enable_stage2: bool = True,
        variant_name: str | None = None,
    ) -> PlanResult:
        """Synthesize component-separated beam & column trajectories on a 4-class map.

        Class IDs: 0=Background, 1=Column, 2=Beam, 3=Joint.
        """
        if class_map.ndim == 3:
            cls = class_map.argmax(axis=-1)
        else:
            cls = class_map

        m_col = (cls == 1).astype(np.uint8)
        m_beam = (cls == 2).astype(np.uint8)
        m_joint = (cls == 3).astype(np.uint8)
        m_solid = ((cls == 2) | (cls == 3)).astype(np.uint8)

        if variant_name is None:
            if not enable_stage1 and not enable_stage2:
                variant_name = "H0"
            elif enable_stage1 and not enable_stage2:
                variant_name = "H1"
            elif not enable_stage1 and enable_stage2:
                variant_name = "H2"
            else:
                variant_name = "H3"

        column_orbits = plan_column_orbits(m_col, standoff_px=self.col_standoff_px)
        vertices = extract_candidate_vertices(m_beam, m_joint)

        if not enable_stage1 and not enable_stage2:
            # Delegate H0 directly to TraditionalGreedyPlanner for canonical baseline
            from .greedy_baseline import TraditionalGreedyPlanner

            return TraditionalGreedyPlanner.from_harp_params(self).plan(
                cls, vertices=vertices, column_orbits=column_orbits
            )

        if enable_stage1:
            raw_edges = extract_candidate_edges(vertices, m_beam, tau=self.tau, k_samples=self.k_samples, max_dist_px=None)
            final_edges = planarize_edges(vertices, raw_edges)
        else:
            # H2: unplanarized graph with D_thresh cutoff (Sec. 5.4.2)
            raw_edges = extract_candidate_edges(
                vertices, m_beam, tau=self.tau, k_samples=self.k_samples, max_dist_px=self.greedy_d_thresh_px
            )
            final_edges = raw_edges

        h_chains, v_chains = stitch_directional_fragments(
            vertices,
            final_edges,
            delta_overlap_px=self.delta_overlap_px,
            delta_y_max_px=self.delta_y_max_px,
            d_max_px=self.d_max_px if enable_stage1 else 1.5,
            enable_stitching=True,
        )

        if enable_stage2:
            # Global chain-family ordering: B_h (ascending y) -> B_v (ascending x)
            b_h = sorted(h_chains, key=lambda c: float(c[:, 1].mean()))
            b_v = sorted(v_chains, key=lambda c: float(c[:, 0].mean()))
            ordered_chains = b_h + b_v
            sweeps = []
            for ch in ordered_chains:
                d_start = ch[1] - ch[0]
                d_start = d_start / max(float(np.linalg.norm(d_start)), 1e-6)
                d_end = ch[-1] - ch[-2]
                d_end = d_end / max(float(np.linalg.norm(d_end)), 1e-6)
                allow_start = not _has_collinear_continuation(ch[0], -d_start, vertices, final_edges)
                allow_end = not _has_collinear_continuation(ch[-1], d_end, vertices, final_edges)
                sweeps.append(
                    _build_adaptive_boustrophedon_sweep(
                        ch,
                        m_solid,
                        s_max_lateral_px=self.s_max_lateral_px,
                        s_max_axial_px=self.s_max_axial_px,
                        allow_start_ext=allow_start,
                        allow_end_ext=allow_end,
                    )
                )
        else:
            # H1: Stage I chains traversed greedily with fixed half-width W_fixed
            ordered_chains = _greedy_chain_order(h_chains + v_chains)
            sweeps = [build_fixed_offset_sweep(ch, w_fixed_px=self.w_fixed_px) for ch in ordered_chains]

        transit_links = _connect_sweeps_with_transit(sweeps)

        return PlanResult(
            variant=variant_name,
            beam_sweeps=sweeps,
            beam_transit_links=transit_links,
            column_orbits=column_orbits,
            beam_edges_raw=raw_edges,
            beam_edges_final=final_edges,
            vertices=vertices,
            chains_ordered=ordered_chains,
        )
