"""Path-planning quantitative evaluator (length, swath coverage) & trajectory plotter.

Matches Section 3.6, Section 5.3.2, Table S3, Table S5, and Fig. 21.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage

from .harp_planner import PlanResult


@dataclass
class PlanningMetrics:
    """Quantitative beam, column, and combined intra-class metrics."""

    variant: str
    beam_length_m: float
    beam_coverage_pct: float
    column_orbits_count: int
    column_length_m: float
    column_coverage_pct: float
    combined_length_m: float
    equal_weight_coverage_pct: float


def compute_polyline_length_px(pts: np.ndarray) -> float:
    """Sum Euclidean segment lengths along a polyline (K, 2)."""
    if len(pts) < 2:
        return 0.0
    diffs = pts[1:] - pts[:-1]
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _draw_segment_on_mask(mask: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> None:
    h, w = mask.shape
    dist = float(np.linalg.norm(p1 - p0))
    steps = max(2, int(math.ceil(dist * 2.0)) + 1)
    xs = np.rint(np.linspace(p0[0], p1[0], steps)).astype(np.int64)
    ys = np.rint(np.linspace(p0[1], p1[1], steps)).astype(np.int64)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    mask[ys[valid], xs[valid]] = True


def rasterize_swath_coverage(
    polylines: list[np.ndarray],
    target_mask: np.ndarray,
    swath_radius_px: float = 8.0,
) -> tuple[float, np.ndarray]:
    """Compute surface coverage (%) of `target_mask` under circular swath dilation."""
    h, w = target_mask.shape
    centerline = np.zeros((h, w), dtype=bool)
    for poly in polylines:
        if len(poly) == 1:
            ix, iy = int(round(poly[0, 0])), int(round(poly[0, 1]))
            if 0 <= ix < w and 0 <= iy < h:
                centerline[iy, ix] = True
            continue
        for k in range(len(poly) - 1):
            _draw_segment_on_mask(centerline, poly[k], poly[k + 1])

    r = int(math.ceil(swath_radius_px))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    struct = (xx * xx + yy * yy) <= (swath_radius_px * swath_radius_px + 1e-6)
    swath = ndimage.binary_dilation(centerline, structure=struct)

    tgt = target_mask > 0
    total_tgt = int(np.sum(tgt))
    if total_tgt == 0:
        return 100.0, swath
    covered = int(np.sum(swath & tgt))
    return 100.0 * float(covered) / float(total_tgt), swath


def evaluate_plan(
    plan: PlanResult,
    class_map: np.ndarray,
    resolution_m_per_px: float = 0.05,
    swath_radius_px: float = 8.0,
) -> PlanningMetrics:
    """Evaluate dedicated beam & column lengths (m), surface coverages (%), and combined stats."""
    cls = class_map.argmax(axis=-1) if class_map.ndim == 3 else class_map
    m_solid = (cls == 2) | (cls == 3)
    m_col = cls == 1

    beam_px = sum(compute_polyline_length_px(s) for s in plan.beam_sweeps)
    transit_px = sum(compute_polyline_length_px(lnk) for lnk in plan.beam_transit_links)
    beam_length_m = (beam_px + transit_px) * float(resolution_m_per_px)

    col_px = sum(compute_polyline_length_px(orb) for orb in plan.column_orbits)
    col_length_m = col_px * float(resolution_m_per_px)

    beam_cov_pct, _ = rasterize_swath_coverage(
        plan.beam_sweeps, m_solid, swath_radius_px=swath_radius_px
    )
    col_cov_pct, _ = rasterize_swath_coverage(
        plan.column_orbits, m_col, swath_radius_px=swath_radius_px
    )

    combined_m = beam_length_m + col_length_m
    eq_cov = 0.5 * (beam_cov_pct + col_cov_pct)

    return PlanningMetrics(
        variant=plan.variant,
        beam_length_m=beam_length_m,
        beam_coverage_pct=beam_cov_pct,
        column_orbits_count=len(plan.column_orbits),
        column_length_m=col_length_m,
        column_coverage_pct=col_cov_pct,
        combined_length_m=combined_m,
        equal_weight_coverage_pct=eq_cov,
    )


def _render_map_underlay(cls: np.ndarray) -> np.ndarray:
    """Create crisp light-background structural underlay matching manuscript Fig. 21."""
    h, w = cls.shape
    canvas = np.full((h, w, 3), 248, dtype=np.uint8)
    canvas[cls == 2] = np.array([210, 232, 224], dtype=np.uint8)  # Beam: soft mint
    canvas[cls == 3] = np.array([242, 214, 198], dtype=np.uint8)  # Joint: soft peach
    canvas[cls == 1] = np.array([175, 200, 224], dtype=np.uint8)  # Column: soft steel blue
    return canvas


def plot_harp_vs_greedy(
    class_map: np.ndarray,
    greedy_plan: PlanResult,
    greedy_metrics: PlanningMetrics,
    harp_plan: PlanResult,
    harp_metrics: PlanningMetrics,
    ablation_metrics: list[PlanningMetrics] | None = None,
    output_path: str | Path = "outputs/demo_harp_vs_greedy.png",
) -> Path:
    """Render publication-grade side-by-side trajectory comparison & ablation summary."""
    cls = class_map.argmax(axis=-1) if class_map.ndim == 3 else class_map
    underlay = _render_map_underlay(cls)

    ncols = 3 if ablation_metrics else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 5.8), dpi=220)
    if ncols == 2:
        ax_list = list(axes)
    else:
        ax_list = list(axes)

    panels = [
        (
            ax_list[0],
            greedy_plan,
            greedy_metrics,
            "H0: Traditional Greedy Heuristic",
            "#C0392B",
        ),
        (
            ax_list[1],
            harp_plan,
            harp_metrics,
            "H3: Full HARP (Stage I + Stage II)",
            "#0D7377",
        ),
    ]

    for ax, plan, metrics, title, beam_color in panels:
        ax.imshow(underlay, origin="upper")
        # Draw raw/final edges faintly
        for a, b in plan.beam_edges_final:
            p0, p1 = plan.vertices[a], plan.vertices[b]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="#7F8C8D", lw=0.65, alpha=0.45, zorder=1)
        # Transit links
        for lnk in plan.beam_transit_links:
            ax.plot(lnk[:, 0], lnk[:, 1], ls="--", lw=0.85, color="#8E44AD", alpha=0.65, zorder=2)
        # Beam sweeps
        for sw in plan.beam_sweeps:
            ax.plot(sw[:, 0], sw[:, 1], lw=1.25, color=beam_color, alpha=0.92, zorder=3)
        # Column orbits
        for orb in plan.column_orbits:
            ax.plot(orb[:, 0], orb[:, 1], lw=1.5, color="#1F4E79", alpha=0.95, zorder=4)

        ax.set_title(
            f"{title}\nBeam: {metrics.beam_length_m:.1f} m ({metrics.beam_coverage_pct:.1f}% cov) | "
            f"Col: {metrics.column_length_m:.1f} m ({metrics.column_coverage_pct:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("X (pixels @ 0.05 m/px)", fontsize=9)
        ax.set_ylabel("Y (pixels @ 0.05 m/px)", fontsize=9)
        ax.tick_params(labelsize=8)

    legend_handles = [
        Patch(facecolor="#D2E8E0", edgecolor="#7F8C8D", label="Beam (M_beam)"),
        Patch(facecolor="#F2D6C6", edgecolor="#7F8C8D", label="Joint (M_joint)"),
        Patch(facecolor="#AFC8E0", edgecolor="#1F4E79", label="Column (M_col)"),
        Line2D([0], [0], color="#C0392B", lw=1.5, label="Greedy Beam Path"),
        Line2D([0], [0], color="#0D7377", lw=1.5, label="HARP Beam Path"),
        Line2D([0], [0], color="#8E44AD", lw=1.0, ls="--", label="Inter-Chain Transit"),
        Line2D([0], [0], color="#1F4E79", lw=1.5, label="Column Orbit"),
    ]
    ax_list[1].legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=7.3,
        framealpha=0.94,
        edgecolor="#BDC3C7",
    )

    if ablation_metrics:
        ax_bar = ax_list[2]
        labels = [m.variant for m in ablation_metrics]
        lengths = [m.beam_length_m for m in ablation_metrics]
        covs = [m.beam_coverage_pct for m in ablation_metrics]
        x = np.arange(len(labels))
        colors = ["#C0392B", "#D68910", "#2E86C1", "#0D7377"][: len(labels)]

        bars = ax_bar.bar(x, lengths, width=0.52, color=colors, alpha=0.88, edgecolor="#2C3E50", linewidth=0.8)
        ax_bar.set_ylabel("Beam Path Length (m)", fontsize=9.5, fontweight="bold", color="#2C3E50")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
        ax_bar.set_ylim(0, max(lengths) * 1.52)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

        ax_cov = ax_bar.twinx()
        ax_cov.plot(x, covs, color="#1A252F", marker="o", lw=2.0, markersize=6, label="Beam Coverage (%)")
        ax_cov.set_ylabel("Beam Surface Coverage (%)", fontsize=9.5, fontweight="bold", color="#1A252F")
        ax_cov.set_ylim(min(covs) - 14.0, 101.2)

        for rect, val, cov in zip(bars, lengths, covs):
            ax_bar.text(
                rect.get_x() + rect.get_width() * 0.5,
                val + max(lengths) * 0.02,
                f"{val:.1f} m\n({cov:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75),
            )
        ax_bar.set_title("H0-H3 Factorial Ablation\n(Path Length vs. Surface Coverage)", fontsize=10.5, fontweight="bold", pad=8)

    fig.suptitle(
        "Synthetic Irregular Underground Garage: Greedy Heuristic (H0) vs. HARP (H3)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out
