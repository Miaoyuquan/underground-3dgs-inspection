"""Traditional Greedy Heuristic baseline (H0) implementing Section 3.4.3.

Exact baseline rules:
  1. Candidate edges formed whenever S(e_ij) >= tau and ||v_i - v_j||_2 < D_thresh,
     without planar conflict pruning or collinear fragment stitching.
  2. Sequential greedy nearest-neighbor traversal from terminal/unvisited vertices
     without global B_h -> B_v chain-family ordering.
  3. Constant symmetric translational offsets p_c +/- W_fixed * n_i without axial
     extension or adaptive ray-casting.
  4. Identical closed perimeter orbits around discrete vertical columns.
"""

from __future__ import annotations

import numpy as np

from src import load_config
from .harp_planner import (
    PlanResult,
    _connect_sweeps_with_transit,
    build_fixed_offset_sweep,
    extract_candidate_edges,
    extract_candidate_vertices,
    plan_column_orbits,
)


class TraditionalGreedyPlanner:
    """Traditional Greedy Heuristic (H0) comparator."""

    def __init__(self, cfg: dict | None = None) -> None:
        plan_cfg = (cfg or load_config()).get("planning", {})
        self.tau = float(plan_cfg.get("beam_mask_tau", 0.80))
        self.k_samples = int(plan_cfg.get("edge_sample_K", 20))
        self.d_thresh_px = float(plan_cfg.get("greedy_d_thresh_px", 140.0))
        self.w_fixed_px = float(plan_cfg.get("greedy_fixed_half_width_px", 6.0))
        self.col_standoff_px = float(plan_cfg.get("column_orbit_standoff_px", 4.0))

    @classmethod
    def from_harp_params(cls, harp: "HARPPlanner") -> "TraditionalGreedyPlanner":
        inst = cls.__new__(cls)
        inst.tau = harp.tau
        inst.k_samples = harp.k_samples
        inst.d_thresh_px = harp.greedy_d_thresh_px
        inst.w_fixed_px = harp.w_fixed_px
        inst.col_standoff_px = harp.col_standoff_px
        return inst

    def plan(
        self,
        class_map: np.ndarray,
        vertices: np.ndarray | None = None,
        column_orbits: list[np.ndarray] | None = None,
    ) -> PlanResult:
        """Synthesize unplanarized greedy nearest-neighbor fixed-offset trajectories."""
        cls = class_map.argmax(axis=-1) if class_map.ndim == 3 else class_map
        m_col = (cls == 1).astype(np.uint8)
        m_beam = (cls == 2).astype(np.uint8)
        m_joint = (cls == 3).astype(np.uint8)

        if column_orbits is None:
            column_orbits = plan_column_orbits(m_col, standoff_px=self.col_standoff_px)
        if vertices is None:
            vertices = extract_candidate_vertices(m_beam, m_joint)

        raw_edges = extract_candidate_edges(
            vertices,
            m_beam,
            tau=self.tau,
            k_samples=self.k_samples,
            max_dist_px=self.d_thresh_px,
        )

        # Greedy nearest-neighbor chain expansion over all unvisited edges
        adj: dict[int, list[int]] = {i: [] for i in range(len(vertices))}
        for a, b in raw_edges:
            adj[a].append(b)
            adj[b].append(a)

        unvisited: set[tuple[int, int]] = {(min(a, b), max(a, b)) for a, b in raw_edges}
        chains: list[np.ndarray] = []

        while unvisited:
            # Prefer a terminal/odd-degree node with unvisited edges, else nearest active node
            active_nodes = sorted({u for e in unvisited for u in e})
            if not chains:
                start_node = min(active_nodes, key=lambda idx: (vertices[idx, 1], vertices[idx, 0]))
            else:
                cur_pos = chains[-1][-1]
                start_node = min(active_nodes, key=lambda idx: float(np.linalg.norm(vertices[idx] - cur_pos)))

            # Expand a chain greedily selecting nearest unvisited adjacent node
            cur = start_node
            pts = [vertices[cur]]
            while True:
                nbrs = [
                    nb
                    for nb in adj[cur]
                    if (min(cur, nb), max(cur, nb)) in unvisited
                ]
                if not nbrs:
                    break
                nxt = min(nbrs, key=lambda nb: float(np.linalg.norm(vertices[nb] - vertices[cur])))
                unvisited.remove((min(cur, nxt), max(cur, nxt)))
                pts.append(vertices[nxt])
                cur = nxt

            chains.append(np.stack(pts, axis=0))

        # Build sweeps per individual edge or chain with fixed half-width W_fixed
        sweeps = [build_fixed_offset_sweep(ch, w_fixed_px=self.w_fixed_px) for ch in chains]
        transit_links = _connect_sweeps_with_transit(sweeps)

        return PlanResult(
            variant="H0",
            beam_sweeps=sweeps,
            beam_transit_links=transit_links,
            column_orbits=column_orbits,
            beam_edges_raw=raw_edges,
            beam_edges_final=raw_edges,
            vertices=vertices,
            chains_ordered=chains,
        )
