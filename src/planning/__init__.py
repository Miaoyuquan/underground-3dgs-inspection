"""Component-separated inspection path planning (HARP, Greedy Baseline, Evaluator)."""

from .harp_planner import (
    HARPPlanner,
    PlanResult,
    cast_contiguous_ray,
    compute_edge_beam_consistency,
    edges_strictly_cross,
    extract_candidate_vertices,
    orientation_2d,
    plan_column_orbits,
    planarize_edges,
    stitch_directional_fragments,
)
from .greedy_baseline import TraditionalGreedyPlanner
from .evaluate_paths import (
    PlanningMetrics,
    compute_polyline_length_px,
    evaluate_plan,
    plot_harp_vs_greedy,
    rasterize_swath_coverage,
)

__all__ = [
    "HARPPlanner",
    "PlanResult",
    "TraditionalGreedyPlanner",
    "PlanningMetrics",
    "cast_contiguous_ray",
    "compute_edge_beam_consistency",
    "compute_polyline_length_px",
    "edges_strictly_cross",
    "evaluate_plan",
    "extract_candidate_vertices",
    "orientation_2d",
    "plan_column_orbits",
    "planarize_edges",
    "plot_harp_vs_greedy",
    "rasterize_swath_coverage",
    "stitch_directional_fragments",
]
