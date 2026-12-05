"""Comprehensive verification suite covering Eqs. (1)-(12), Algorithm 1, M0-M3, and H0-H3."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import load_config
from src.reconstruction import (
    GaussianCloud,
    compute_3dgs_loss_eq2,
    compute_c2c_metrics,
    compute_keyframe_indices,
    evaluate_gaussian_density_eq1,
    read_gaussian_ply,
    rgb_to_sh_dc,
    umeyama_alignment,
    write_gaussian_ply,
)
from src.segmentation import (
    GaussianManifoldPE,
    OpacityWeightedConfidenceLoss,
    assemble_regularized_precision,
    build_gs_ptv3_variant,
    compute_derived_precision,
    compute_factorial_synergy,
    compute_inverse_log_class_weights,
    compute_patch_mahalanobis,
    compute_segmentation_metrics,
    hilbert3d_encode,
    quaternion_to_rotation_matrix,
    serialize_points,
    split_within_space_midline,
    voxelize_gaussians,
)
from src.completion import (
    CompletionMetrics,
    ConditionalDiffusionUNet,
    ConditionalLDM,
    Pix2PixModel,
    StructuralMapVAE,
    decode_rgb_to_classes,
    encode_classes_to_rgb,
    evaluate_8cell_macro_mean,
    project_3d_semantics_to_2d,
)
from src.planning import (
    HARPPlanner,
    cast_contiguous_ray,
    compute_edge_beam_consistency,
    edges_strictly_cross,
    evaluate_plan,
    planarize_edges,
    stitch_directional_fragments,
)
from scripts.run_end_to_end_demo import build_synthetic_garage_floorplan, run_demo


class TestConfigAndSchema(unittest.TestCase):
    def test_default_config_locked_values(self) -> None:
        cfg = load_config()
        rec, seg, comp, plan = cfg["reconstruction"], cfg["segmentation"], cfg["completion"], cfg["planning"]

        self.assertEqual(rec["keyframe_hz"], 0.5)
        self.assertEqual(rec["keyframe_resolution"], "2K")
        self.assertEqual(rec["gs_iterations"], 30000)
        self.assertAlmostEqual(rec["gs_lambda_dssim"], 0.2)
        self.assertEqual(rec["c2c_alignment_dof"], "Sim3")
        self.assertEqual(rec["c2c_direction"], "recon_to_tls")
        self.assertAlmostEqual(rec["engineering_tolerance_m"], 0.10)

        self.assertEqual(seg["num_classes"], 6)
        self.assertEqual(seg["base_input_features"], "XYZ+RGB")
        self.assertAlmostEqual(seg["voxel_size_m"], 0.10)
        self.assertEqual(seg["voxel_aggregation"], "representative_highest_opacity")
        self.assertEqual(seg["max_crop_points"], 25600)
        self.assertEqual(seg["epochs"], 200)
        self.assertEqual(seg["batch_size"], 4)
        self.assertEqual(seg["optimizer"], "AdamW")
        self.assertAlmostEqual(seg["lr"], 0.01)
        self.assertAlmostEqual(seg["weight_decay"], 0.05)
        self.assertEqual(seg["scheduler"], "OneCycleLR")
        self.assertAlmostEqual(seg["warmup_ratio"], 0.05)
        self.assertAlmostEqual(seg["gmpe_ridge_eps"], 1.0e-4)
        self.assertEqual(seg["gmpe_embed_dim"], 64)
        self.assertEqual(seg["gmpe_injection"], "attention_bias")
        self.assertAlmostEqual(seg["owcl_log_offset"], 1.2)
        self.assertTrue(seg["owcl_detach_opacity"])

        self.assertEqual(comp["map_size"], 512)
        self.assertEqual(comp["map_channels"], 4)
        self.assertEqual(comp["z_projection_priority"], ["Joint", "Column", "Beam", "Background"])
        self.assertEqual(comp["vae_input_codec"], "rgb_palette_3ch")
        self.assertEqual(comp["vae_latent_downsample"], 8)
        self.assertEqual(comp["diffusion_timesteps"], 1000)
        self.assertEqual(comp["ddim_steps"], 50)
        self.assertAlmostEqual(comp["ddim_eta"], 0.0)
        self.assertAlmostEqual(comp["lr"], 1.0e-4)
        self.assertAlmostEqual(comp["pix2pix_lambda_l1"], 100.0)
        self.assertEqual(comp["augmentation"], "random_crop_flip_rotation_occlusion")

        self.assertAlmostEqual(plan["map_resolution_m_per_px"], 0.05)
        self.assertAlmostEqual(plan["beam_mask_tau"], 0.80)
        self.assertEqual(plan["edge_sample_K"], 20)
        self.assertAlmostEqual(plan["stitch_delta_overlap_px"], 8.0)
        self.assertAlmostEqual(plan["stitch_delta_y_max_px"], 12.0)
        self.assertAlmostEqual(plan["stitch_d_max_px"], 80.0)
        self.assertAlmostEqual(plan["raycast_lateral_cap_s_max_px"], 18.0)
        self.assertAlmostEqual(plan["raycast_axial_cap_px"], 24.0)
        self.assertAlmostEqual(plan["greedy_d_thresh_px"], 140.0)
        self.assertAlmostEqual(plan["greedy_fixed_half_width_px"], 6.0)
        self.assertAlmostEqual(plan["column_orbit_standoff_px"], 4.0)
        self.assertAlmostEqual(plan["coverage_swath_radius_px"], 8.0)


class TestStage1Reconstruction(unittest.TestCase):
    def test_keyframe_indices(self) -> None:
        idx = compute_keyframe_indices(3600, source_fps=60.0, target_hz=0.5)
        self.assertEqual(len(idx), 30)
        self.assertEqual(idx[0], 0)
        self.assertEqual(idx[1], 120)

    def test_eq1_gaussian_density_and_anisotropy(self) -> None:
        mu = torch.tensor([[0.0, 0.0, 0.0]])
        scale = torch.tensor([[1.0, 1.0, 0.05]])  # flat surface splat
        quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        alpha = torch.tensor([0.9])
        queries = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.2]])
        g = evaluate_gaussian_density_eq1(queries, mu, scale, quat, alpha)[0]
        self.assertAlmostEqual(float(g[0]), 0.9, places=5)
        self.assertGreater(float(g[1]), float(g[2]))

    def test_eq2_3dgs_loss(self) -> None:
        img = torch.rand(1, 3, 32, 32)
        self.assertAlmostEqual(float(compute_3dgs_loss_eq2(img, img, lambda_dssim=0.2)), 0.0, places=5)
        noisy = (img + 0.15).clamp(0.0, 1.0)
        self.assertGreater(float(compute_3dgs_loss_eq2(noisy, img, lambda_dssim=0.2)), 0.0)

    def test_ply_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        rgb = rng.uniform(0.0, 1.0, size=(32, 3)).astype(np.float32)
        cloud = GaussianCloud(
            xyz=rng.normal(size=(32, 3)).astype(np.float32),
            scale=rng.uniform(0.01, 0.3, size=(32, 3)).astype(np.float32),
            quat=rng.normal(size=(32, 4)).astype(np.float32),
            opacity=rng.uniform(0.05, 0.99, size=(32,)).astype(np.float32),
            sh_dc=rgb_to_sh_dc(rgb),
            rgb=rgb,
            labels=rng.integers(0, 6, size=(32,), dtype=np.int64),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = write_gaussian_ply(Path(tmp) / "test.ply", cloud)
            loaded = read_gaussian_ply(p)
        np.testing.assert_allclose(loaded.xyz, cloud.xyz, atol=1e-5)
        np.testing.assert_allclose(loaded.scale, cloud.scale, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(loaded.opacity, cloud.opacity, atol=1e-4)
        np.testing.assert_array_equal(loaded.labels, cloud.labels)

    def test_c2c_umeyama_sim3_and_se3(self) -> None:
        rng = np.random.default_rng(12)
        src = rng.uniform(-10.0, 10.0, size=(200, 3))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        t_true = np.array([4.2, -1.5, 0.9])
        c_true = 1.37
        dst = c_true * (src @ q.T) + t_true

        res = umeyama_alignment(src, dst, allow_scale=True)
        self.assertAlmostEqual(res.scale, c_true, places=5)
        self.assertAlmostEqual(float(np.linalg.det(res.rotation)), 1.0, places=5)
        np.testing.assert_allclose(res.aligned_points, dst, atol=1e-5)

        met = compute_c2c_metrics(src, dst, align=True, align_dof="Sim3", tolerance_m=0.10, run_icp=True)
        self.assertTrue(met.passes_tolerance)
        self.assertLess(met.mae_m, 1e-4)


class TestStage2Segmentation(unittest.TestCase):
    def test_gmpe_algorithm1_and_eq3(self) -> None:
        torch.manual_seed(0)
        q = torch.tensor([[2.0, 0.5, -1.0, 0.3], [1.0, 0.0, 0.0, 0.0]])  # unnormalized input
        r = quaternion_to_rotation_matrix(q)
        eye = torch.eye(3).unsqueeze(0).expand(2, -1, -1)
        self.assertTrue(torch.allclose(torch.bmm(r, r.transpose(1, 2)), eye, atol=1e-5))
        self.assertTrue(torch.allclose(torch.linalg.det(r), torch.ones(2), atol=1e-5))

        # Degenerate flat splat along z -> ridge regularization eps = 1e-4
        scale = torch.tensor([[0.5, 0.5, 0.0]])
        eps = 1e-4
        sig_tilde, sig_inv = assemble_regularized_precision(scale, q[:1], eps=eps)
        eigvals = torch.linalg.eigvalsh(sig_tilde[0])
        self.assertGreaterEqual(float(eigvals.min()), eps - 1e-7)
        self.assertTrue(torch.allclose(torch.bmm(sig_tilde, sig_inv), torch.eye(3).unsqueeze(0), atol=5e-4))

        # Asymmetry and tangent vs normal anisotropy
        p_patch = torch.tensor([[[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.2]]])
        s_patch = torch.tensor([[[0.5, 0.5, 0.005], [0.02, 0.02, 0.4], [0.1, 0.1, 0.1]]])
        q_patch = torch.tensor([[[1.0, 0.0, 0.0, 0.0]] * 3])
        q_ij, _, f_ij, _ = compute_patch_mahalanobis(p_patch, s_patch, q_patch, p_patch, eps=1e-4)
        self.assertEqual(tuple(f_ij.shape), (1, 3, 3, 4))
        self.assertGreaterEqual(float(q_ij.min()), 0.0)
        self.assertAlmostEqual(float(q_ij[0, 0, 0]), 0.0, places=6)
        # Tangent displacement (0 -> 1) << equal-norm normal displacement (0 -> 2)
        self.assertLess(float(q_ij[0, 0, 1]), float(q_ij[0, 0, 2]) * 0.01)
        # Asymmetric precision: q_01 != q_10
        self.assertNotAlmostEqual(float(q_ij[0, 0, 1]), float(q_ij[0, 1, 0]), places=2)

        gmpe = GaussianManifoldPE(embed_dim=64, num_heads=4, eps=1e-4)
        p_patch.requires_grad_(True)
        bias = gmpe(p_patch, s_patch, q_patch)
        self.assertEqual(tuple(bias.shape), (1, 4, 3, 3))
        bias.sum().backward()
        self.assertIsNotNone(p_patch.grad)

    def test_owcl_eq4_eq5_and_detach(self) -> None:
        freqs = [0.42, 0.10, 0.14, 0.17, 0.15, 0.02]
        w = compute_inverse_log_class_weights(freqs, num_classes=6, log_offset=1.2)
        self.assertAlmostEqual(float(w[5]), 1.0 / math.log(1.2 + 0.02), places=5)
        self.assertGreater(float(w[5]), float(w[0]))

        logits = torch.randn(20, 6, requires_grad=True)
        targets = torch.randint(0, 6, (20,))
        opacity = torch.full((20,), 0.5, requires_grad=True)

        crit_owcl = OpacityWeightedConfidenceLoss(class_freqs=freqs, use_owcl=True, detach_opacity=True)
        crit_base = OpacityWeightedConfidenceLoss(class_freqs=freqs, use_owcl=False)

        loss_owcl = crit_owcl(logits, targets, opacity=opacity)
        loss_base = crit_base(logits, targets, opacity=opacity)
        # Strict 1/N normalization: opacity=0.5 gives exactly 0.5 * unweighted loss
        self.assertAlmostEqual(float(loss_owcl / loss_base), 0.5, places=5)

        loss_owcl.backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNone(opacity.grad)

    def test_serialization_and_voxelization(self) -> None:
        # Two points in same 0.1m voxel: higher opacity must win
        xyz = np.array([[0.01, 0.01, 0.01], [0.02, 0.02, 0.02], [1.0, 1.0, 1.0]], dtype=np.float32)
        opacity = np.array([0.10, 0.95, 0.80], dtype=np.float32)
        labels = np.array([0, 5, 3], dtype=np.int64)
        cloud = GaussianCloud(
            xyz=xyz,
            scale=np.ones((3, 3), dtype=np.float32) * 0.05,
            quat=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)).astype(np.float32),
            opacity=opacity,
            sh_dc=np.zeros((3, 3), dtype=np.float32),
            labels=labels,
        )
        vox = voxelize_gaussians(cloud, voxel_size_m=0.10)
        self.assertEqual(len(vox), 2)
        self.assertIn(5, vox.labels.tolist())
        self.assertNotIn(0, vox.labels.tolist())

        # Hilbert 3D bijectivity and Manhattan-1 continuity on 8^3 grid
        g = torch.stack(
            torch.meshgrid(torch.arange(8), torch.arange(8), torch.arange(8), indexing="ij"), dim=-1
        ).reshape(-1, 3)
        h = hilbert3d_encode(g, bits=3)
        self.assertEqual(len(torch.unique(h)), 512)
        ordered = g[torch.argsort(h)]
        steps = (ordered[1:] - ordered[:-1]).abs().sum(dim=-1)
        self.assertTrue(bool((steps == 1).all()))

        pts = torch.rand(2, 100, 3) * 10.0
        for order in ("z", "z-trans", "hilbert", "hilbert-trans"):
            s_idx, i_idx = serialize_points(pts, order=order)
            restored = torch.gather(torch.gather(pts, 1, s_idx.unsqueeze(-1).expand(-1, -1, 3)), 1, i_idx.unsqueeze(-1).expand(-1, -1, 3))
            self.assertTrue(torch.allclose(restored, pts))

    def test_gs_ptv3_variants_m0_to_m3_and_metrics(self) -> None:
        xyz = torch.rand(1, 64, 3) * 8.0
        rgb = torch.rand(1, 64, 3)
        scale = torch.rand(1, 64, 3) * 0.2 + 0.01
        quat = torch.randn(1, 64, 4)
        opacity = torch.rand(1, 64)
        targets = torch.randint(0, 6, (1, 64))

        for var in ("M0", "M1", "M2", "M3"):
            model, crit = build_gs_ptv3_variant(var, preset="lite")
            logits = model(xyz, rgb, scale, quat)
            self.assertEqual(tuple(logits.shape), (1, 64, 6))
            loss = crit(logits, targets, opacity=opacity)
            loss.backward()

        # Verify exact precision identity: Precision = (IoU^{-1} - Acc^{-1} + 1)^{-1}
        rng = np.random.default_rng(3)
        preds = rng.integers(0, 6, size=500)
        targs = rng.integers(0, 6, size=500)
        met = compute_segmentation_metrics(preds, targs, num_classes=6)
        np.testing.assert_allclose(met.derived_precision_per_class, met.precision_per_class, atol=1e-10)

        # Table 6 synergy identity check: 74.68 - 72.04 - [(73.58 - 72.04) + (72.89 - 72.04)] = +0.25
        syn = compute_factorial_synergy(72.04, 73.58, 72.89, 74.68)
        self.assertAlmostEqual(syn, 0.25, places=4)


class TestStage3Completion(unittest.TestCase):
    def test_orthographic_projection_and_palette_roundtrip(self) -> None:
        # Overlapping points at (0, 0): Floor(1), Vehicle(2), Beam(3), Column(4), Joint(5)
        xyz = np.array(
            [
                [0.0, 0.0, 0.0],   # Floor -> Bg
                [0.0, 0.0, 1.0],   # Vehicle -> Bg
                [0.0, 0.0, 3.0],   # Beam
                [0.0, 0.0, 2.0],   # Column
                [0.0, 0.0, 3.2],   # Joint (highest priority!)
                [2.0, 0.0, 3.0],   # Beam
                [2.0, 0.0, 0.0],   # Floor must NOT overwrite Beam!
                [-2.0, 0.0, 1.5],  # Column
            ],
            dtype=np.float32,
        )
        labels = np.array([1, 2, 3, 4, 5, 3, 1, 4], dtype=np.int64)
        cls_map, one_hot = project_3d_semantics_to_2d(
            xyz, labels, map_size=128, resolution_m_per_px=0.10, center_xy=(0.0, 0.0)
        )
        np.testing.assert_allclose(one_hot.sum(axis=-1), 1.0)
        # Center (row=64, col=64): Joint (3) wins over Floor/Vehicle/Beam/Column
        self.assertEqual(int(cls_map[64, 64]), 3)
        # (2.0, 0.0) -> Beam (2), not overwritten by Floor
        self.assertEqual(int(cls_map[64, 84]), 2)
        # (-2.0, 0.0) -> Column (1)
        self.assertEqual(int(cls_map[64, 44]), 1)

        rgb = encode_classes_to_rgb(torch.from_numpy(cls_map))
        decoded, decoded_oh = decode_rgb_to_classes(rgb)
        self.assertTrue(torch.equal(decoded.squeeze(0), torch.from_numpy(cls_map)))
        self.assertTrue(torch.allclose(decoded_oh.squeeze(0).permute(1, 2, 0), torch.from_numpy(one_hot)))

    def test_pix2pix_eq6_and_ldm_eq7_ddim_deterministic(self) -> None:
        x = torch.zeros(1, 4, 64, 64)
        x[:, 0] = 1.0
        y = x.clone()

        p2p = Pix2PixModel(in_channels=4, out_channels=4, base_channels=16, lambda_l1=100.0)
        probs = p2p(x)
        self.assertEqual(tuple(probs.shape), (1, 4, 64, 64))
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(1, 64, 64), atol=1e-5))
        loss_g, _ = p2p.generator_loss(x, y)
        loss_g.backward()

        vae = StructuralMapVAE(in_channels=3, latent_channels=4, base_channels=16)
        unet = ConditionalDiffusionUNet(latent_channels=4, cond_channels=4, base_channels=16, time_emb_dim=32)
        ldm = ConditionalLDM(vae=vae, unet=unet, timesteps=1000)
        self.assertTrue(bool((ldm.alphas_cumprod[:-1] > ldm.alphas_cumprod[1:]).all()))

        loss_ldm = ldm.compute_loss(x, y)
        loss_ldm.backward()

        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        out1, _, _ = ldm.ddim_sample(x, num_steps=50, eta=0.0, generator=g1)
        out2, _, _ = ldm.ddim_sample(x, num_steps=50, eta=0.0, generator=g2)
        self.assertTrue(torch.equal(out1, out2))

        # Verify Table S2 8-cell macro-mean arithmetic
        s3 = CompletionMetrics(iou_per_class=np.array([0.9143, 0.8845, 0.8475, 0.8154]), miou=0.8654)
        s4 = CompletionMetrics(iou_per_class=np.array([0.9292, 0.6856, 0.7512, 0.6254]), miou=0.7479)
        self.assertAlmostEqual(evaluate_8cell_macro_mean(s3, s4), 0.8066375, places=6)


class TestStage4Planning(unittest.TestCase):
    def test_eq8_beam_consistency_symmetry(self) -> None:
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[48:53, 15:86] = 1
        va = np.array([10.0, 50.0])
        vb = np.array([90.0, 50.0])
        s_ab = compute_edge_beam_consistency(va, vb, mask, k_samples=20)
        s_ba = compute_edge_beam_consistency(vb, va, mask, k_samples=20)
        self.assertEqual(s_ab, s_ba)
        self.assertGreaterEqual(s_ab, 0.80)

    def test_eq9_planarization_and_tjunction_exemption(self) -> None:
        # X-crossing pair vs T-junction
        a, b = np.array([0.0, 0.0]), np.array([10.0, 10.0])
        c, d = np.array([0.0, 10.0]), np.array([10.0, 0.0])
        self.assertTrue(edges_strictly_cross(a, b, c, d))

        # T-junction: endpoint (5, 5) lies right on (0,0)-(10,10) -> exempted (False)
        t0, t1 = np.array([5.0, 5.0]), np.array([5.0, 15.0])
        self.assertFalse(edges_strictly_cross(a, b, t0, t1))

        verts = np.array([[0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]])
        kept = planarize_edges(verts, [(0, 1), (2, 3)])
        self.assertEqual(len(kept), 1)

    def test_eq10_collinear_fragment_stitching(self) -> None:
        # Broken horizontal beam with 25-px gap (< 80 px) + distinct row 60 px away
        verts = np.array(
            [
                [10.0, 50.0],
                [60.0, 50.0],
                [85.0, 52.0],
                [150.0, 52.0],
                [10.0, 110.0],
                [150.0, 110.0],
            ]
        )
        h_chains, v_chains = stitch_directional_fragments(
            verts,
            [(0, 1), (2, 3), (4, 5)],
            delta_overlap_px=8.0,
            delta_y_max_px=12.0,
            d_max_px=80.0,
            enable_stitching=True,
        )
        self.assertEqual(len(v_chains), 0)
        self.assertEqual(len(h_chains), 2)

    def test_eq11_raycast_lateral_cap_s_max(self) -> None:
        # Cross shape: horizontal beam y in [46..54], long vertical crossing beam x in [46..54]
        m_solid = np.zeros((100, 100), dtype=np.uint8)
        m_solid[46:55, 10:90] = 1
        m_solid[5:95, 46:55] = 1
        # Normal probe right on crossing vertical beam MUST cap at s_max=18.0 (never shoot to y=5 or 95)
        d = cast_contiguous_ray(m_solid, np.array([50.0, 50.0]), np.array([0.0, 1.0]), s_max_px=18.0)
        self.assertLessEqual(d, 18.0)
        self.assertAlmostEqual(d, 18.0, places=5)
        # Normal probe away from intersection stops strictly at beam sidewall (~4 px)
        d_body = cast_contiguous_ray(m_solid, np.array([25.0, 50.0]), np.array([0.0, 1.0]), s_max_px=18.0)
        self.assertLessEqual(d_body, 5.0)
        # Zero fallback outside M_solid
        d_out = cast_contiguous_ray(m_solid, np.array([25.0, 20.0]), np.array([0.0, 1.0]), s_max_px=18.0)
        self.assertEqual(d_out, 0.0)

    def test_harp_h0_to_h3_on_irregular_synthetic_garage(self) -> None:
        cfg = load_config()
        gt_map, _, _ = build_synthetic_garage_floorplan(map_size=cfg["completion"]["map_size"])
        planner = HARPPlanner(cfg)
        res_m = cfg["planning"]["map_resolution_m_per_px"]
        swath_r = cfg["planning"]["coverage_swath_radius_px"]

        m0 = evaluate_plan(planner.plan(gt_map, enable_stage1=False, enable_stage2=False, variant_name="H0"), gt_map, res_m, swath_r)
        m1 = evaluate_plan(planner.plan(gt_map, enable_stage1=True, enable_stage2=False, variant_name="H1"), gt_map, res_m, swath_r)
        m2 = evaluate_plan(planner.plan(gt_map, enable_stage1=False, enable_stage2=True, variant_name="H2"), gt_map, res_m, swath_r)
        m3 = evaluate_plan(planner.plan(gt_map, enable_stage1=True, enable_stage2=True, variant_name="H3"), gt_map, res_m, swath_r)

        # Invariant column orbits across H0-H3
        for met in (m1, m2, m3):
            self.assertEqual(met.column_orbits_count, m0.column_orbits_count)
            self.assertAlmostEqual(met.column_length_m, m0.column_length_m, places=5)

        # Full HARP (H3) achieves shorter beam path AND higher/equal coverage than Greedy (H0)
        self.assertLess(m3.beam_length_m, m0.beam_length_m)
        self.assertGreaterEqual(m3.beam_coverage_pct, m0.beam_coverage_pct)


class TestEndToEndDemo(unittest.TestCase):
    def test_run_demo_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_demo(Path(tmp), seg_epochs=3, comp_epochs=2)
            self.assertTrue(summary["stage1_reconstruction"]["passes_0_10m_tolerance"])
            self.assertIn("M3", summary["stage2_segmentation_m0_m3"])
            self.assertIn("H3", summary["stage4_planning_h0_h3"])
            self.assertTrue(Path(summary["artifacts"]["figure"]).exists())
            self.assertTrue((Path(tmp) / "demo_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
