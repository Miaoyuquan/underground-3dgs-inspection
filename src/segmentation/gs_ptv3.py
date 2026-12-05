"""Gaussian-informed Point Transformer V3 (GS-PTv3) architecture.

Supports all 2x2 factorial variants (Section 3.3 & Section 5.4.1):
  - M0: PTv3 (Base)   -> enable_gmpe=False, use_owcl=False
  - M1: PTv3 + GM-PE  -> enable_gmpe=True,  use_owcl=False
  - M2: PTv3 + OWCL   -> enable_gmpe=False, use_owcl=True
  - M3: GS-PTv3 Full  -> enable_gmpe=True,  use_owcl=True
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gm_pe import EuclideanRelativePE, GaussianManifoldPE
from .owcl_loss import OpacityWeightedConfidenceLoss
from .serialization import serialize_points


class EnhancedConditionalPE(nn.Module):
    """xCPE: Depthwise 1D convolution + residual linear layer over serialized 1D sequence."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, C) already sorted along space-filling curve."""
        h = self.norm(x).transpose(1, 2)  # (B, C, N)
        h = self.dw_conv(h).transpose(1, 2)
        return x + self.proj(h)


class SerializedPatchAttention(nn.Module):
    """Localized O(N) serialized patch self-attention with GM-PE or Euclidean PE."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        patch_size: int = 64,
        enable_gmpe: bool = True,
        gmpe_embed_dim: int = 64,
        gmpe_ridge_eps: float = 1e-4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads}).")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.patch_size = patch_size
        self.enable_gmpe = enable_gmpe

        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(channels, channels)
        self.proj_drop = nn.Dropout(proj_drop)

        if enable_gmpe:
            self.pos_enc: nn.Module = GaussianManifoldPE(
                embed_dim=gmpe_embed_dim,
                num_heads=num_heads,
                eps=gmpe_ridge_eps,
            )
        else:
            self.pos_enc = EuclideanRelativePE(
                embed_dim=gmpe_embed_dim,
                num_heads=num_heads,
            )

    def forward(
        self,
        x_sorted: torch.Tensor,
        p_sorted: torch.Tensor,
        s_sorted: torch.Tensor,
        q_sorted: torch.Tensor,
        valid_sorted: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run O(N) local patch self-attention on serialized tensors of shape (B, N, C)."""
        bsz, n_pts, ch = x_sorted.shape
        k_patch = min(self.patch_size, max(n_pts, 1))
        pad_len = (k_patch - (n_pts % k_patch)) % k_patch

        if valid_sorted is None:
            valid_mask = torch.ones((bsz, n_pts), dtype=torch.bool, device=x_sorted.device)
        else:
            valid_mask = valid_sorted.bool()

        if pad_len > 0:
            x_pad = F.pad(x_sorted, (0, 0, 0, pad_len))
            p_pad = F.pad(p_sorted, (0, 0, 0, pad_len))
            s_pad = F.pad(s_sorted, (0, 0, 0, pad_len), value=1.0)
            q_pad = F.pad(q_sorted, (0, 0, 0, pad_len))
            q_pad[:, n_pts:, 0] = 1.0
            valid_pad = F.pad(valid_mask, (0, pad_len), value=False)
        else:
            x_pad, p_pad, s_pad, q_pad, valid_pad = x_sorted, p_sorted, s_sorted, q_sorted, valid_mask

        n_total = x_pad.shape[1]
        num_patches = n_total // k_patch

        xp = self.norm(x_pad).view(bsz * num_patches, k_patch, ch)
        pp = p_pad.view(bsz * num_patches, k_patch, 3)
        sp = s_pad.view(bsz * num_patches, k_patch, 3)
        qp = q_pad.view(bsz * num_patches, k_patch, 4)
        vp = valid_pad.view(bsz * num_patches, k_patch)

        qkv = self.qkv(xp).view(bsz * num_patches, k_patch, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, P, H, K, D)
        q_mat, k_mat, v_mat = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q_mat, k_mat.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if self.enable_gmpe:
            pe_bias = self.pos_enc(pp, sp, qp)  # (P, H, K, K)
        else:
            pe_bias = self.pos_enc(pp)
        scores = scores + pe_bias

        # Mask padded keys (ensure valid query tokens attend only to valid key tokens)
        key_invalid = ~vp[:, None, None, :]  # (P, 1, 1, K)
        # Keep diagonal unmasked if a whole patch happens to be padded so softmax stays finite
        all_invalid = key_invalid.all(dim=-1, keepdim=True)
        safe_mask = key_invalid & (~all_invalid)
        scores = scores.masked_fill(safe_mask, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v_mat)  # (P, H, K, D)
        out = out.transpose(1, 2).contiguous().view(bsz * num_patches, k_patch, ch)
        out = self.proj_drop(self.proj(out))
        out = out.view(bsz, n_total, ch)[:, :n_pts, :]
        return x_sorted + out


class PTv3Block(nn.Module):
    """Single serialized Point Transformer V3 block: xCPE -> Patch Attn -> MLP."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        order: str = "z",
        voxel_size_m: float = 0.10,
        patch_size: int = 64,
        enable_gmpe: bool = True,
        gmpe_embed_dim: int = 64,
        gmpe_ridge_eps: float = 1e-4,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.order = order
        self.voxel_size_m = voxel_size_m

        self.xcpe = EnhancedConditionalPE(channels)
        self.attn = SerializedPatchAttention(
            channels=channels,
            num_heads=num_heads,
            patch_size=patch_size,
            enable_gmpe=enable_gmpe,
            gmpe_embed_dim=gmpe_embed_dim,
            gmpe_ridge_eps=gmpe_ridge_eps,
        )
        hidden = int(channels * mlp_ratio)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        p: torch.Tensor,
        s: torch.Tensor,
        q: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sort_idx, inv_idx = serialize_points(p, order=self.order, voxel_size_m=self.voxel_size_m)
        idx3 = sort_idx.unsqueeze(-1).expand(-1, -1, 3)
        idx4 = sort_idx.unsqueeze(-1).expand(-1, -1, 4)
        idx_c = sort_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])

        x_s = torch.gather(x, 1, idx_c)
        p_s = torch.gather(p, 1, idx3)
        s_s = torch.gather(s, 1, idx3)
        q_s = torch.gather(q, 1, idx4)
        v_s = torch.gather(valid_mask, 1, sort_idx) if valid_mask is not None else None

        x_s = self.xcpe(x_s)
        x_s = self.attn(x_s, p_s, s_s, q_s, v_s)
        x_s = x_s + self.mlp(self.norm2(x_s))

        inv_c = inv_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return torch.gather(x_s, 1, inv_c)


class SerializedStridePool(nn.Module):
    """Downsample serialized token sequence by stride=2 with exact unpooling map."""

    def __init__(self, in_channels: int, out_channels: int, min_scale: float = 0.10) -> None:
        super().__init__()
        self.min_scale = min_scale
        self.proj = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        p: torch.Tensor,
        s: torch.Tensor,
        q: torch.Tensor,
        voxel_size_m: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        bsz, n_pts, ch = x.shape
        sort_idx, inv_idx = serialize_points(p, order="z", voxel_size_m=voxel_size_m)
        idx_c = sort_idx.unsqueeze(-1).expand(-1, -1, ch)
        idx3 = sort_idx.unsqueeze(-1).expand(-1, -1, 3)
        idx4 = sort_idx.unsqueeze(-1).expand(-1, -1, 4)

        xs = torch.gather(x, 1, idx_c)
        ps = torch.gather(p, 1, idx3)
        ss = torch.gather(s, 1, idx3)
        qs = torch.gather(q, 1, idx4)

        pad = n_pts % 2
        if pad:
            xs = F.pad(xs, (0, 0, 0, 1))
            ps = F.pad(ps, (0, 0, 0, 1))
            ps[:, -1] = ps[:, -2]
            ss = F.pad(ss, (0, 0, 0, 1))
            ss[:, -1] = ss[:, -2]
            qs = F.pad(qs, (0, 0, 0, 1))
            qs[:, -1] = qs[:, -2]

        m = xs.shape[1] // 2
        xs_pair = xs.view(bsz, m, 2, ch)
        x_pool = self.proj(xs_pair.max(dim=2).values)

        ps_pair = ps.view(bsz, m, 2, 3)
        ss_pair = ss.view(bsz, m, 2, 3)
        qs_pair = qs.view(bsz, m, 2, 4)

        # Pick dominant primitive per pair by ellipsoid volume
        vol = ss_pair.prod(dim=-1)  # (B, M, 2)
        dom = vol.argmax(dim=-1)  # (B, M)
        dom3 = dom.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 3)
        dom4 = dom.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, 4)

        p_pool = ps_pair.mean(dim=2)
        s_pool = torch.gather(ss_pair, 2, dom3).squeeze(2).clamp_min(self.min_scale)
        q_pool = torch.gather(qs_pair, 2, dom4).squeeze(2)

        pool_ctx = {"n_pts": n_pts, "inv_idx": inv_idx}
        return x_pool, p_pool, s_pool, q_pool, pool_ctx


class SerializedUnpool(nn.Module):
    """Unpool coarse features back to fine tokens and fuse with encoder skip."""

    def __init__(self, coarse_channels: int, skip_channels: int) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Linear(coarse_channels + skip_channels, skip_channels),
            nn.LayerNorm(skip_channels),
            nn.GELU(),
        )

    def forward(
        self,
        x_coarse: torch.Tensor,
        x_skip: torch.Tensor,
        pool_ctx: dict,
    ) -> torch.Tensor:
        n_pts = pool_ctx["n_pts"]
        inv_idx = pool_ctx["inv_idx"]
        up_sorted = x_coarse.repeat_interleave(2, dim=1)[:, :n_pts, :]
        inv_c = inv_idx.unsqueeze(-1).expand(-1, -1, up_sorted.shape[-1])
        up_orig = torch.gather(up_sorted, 1, inv_c)
        return self.fuse(torch.cat([up_orig, x_skip], dim=-1))


class GSPTv3(nn.Module):
    """Complete runnable Gaussian-informed Point Transformer V3 (GS-PTv3).

    Consumes base features XYZ+RGB (6 channels) alongside explicit 3DGS
    attributes (mu=xyz, scale, quat) for GM-PE modulation.
    """

    def __init__(
        self,
        num_classes: int = 6,
        enc_channels: Sequence[int] = (32, 64, 128, 256),
        enc_depths: Sequence[int] = (2, 2, 2, 2),
        enc_num_heads: Sequence[int] = (2, 4, 8, 16),
        patch_size: int = 64,
        voxel_size_m: float = 0.10,
        enable_gmpe: bool = True,
        gmpe_embed_dim: int = 64,
        gmpe_ridge_eps: float = 1e-4,
        serialization_orders: Sequence[str] = ("z", "z-trans", "hilbert", "hilbert-trans"),
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        if not (len(enc_channels) == len(enc_depths) == len(enc_num_heads)):
            raise ValueError("enc_channels, enc_depths, and enc_num_heads must match in length.")

        self.num_classes = num_classes
        self.enable_gmpe = enable_gmpe
        self.voxel_size_m = voxel_size_m
        self.orders = list(serialization_orders)
        num_stages = len(enc_channels)

        self.stem = nn.Sequential(
            nn.Linear(6, enc_channels[0]),
            nn.LayerNorm(enc_channels[0]),
            nn.GELU(),
        )

        self.enc_stages = nn.ModuleList()
        self.pools = nn.ModuleList()
        block_counter = 0
        for st in range(num_stages):
            blocks = nn.ModuleList()
            cur_voxel = voxel_size_m * (2 ** st)
            for _ in range(enc_depths[st]):
                order = self.orders[block_counter % len(self.orders)]
                blocks.append(
                    PTv3Block(
                        channels=enc_channels[st],
                        num_heads=enc_num_heads[st],
                        order=order,
                        voxel_size_m=cur_voxel,
                        patch_size=patch_size,
                        enable_gmpe=enable_gmpe,
                        gmpe_embed_dim=gmpe_embed_dim,
                        gmpe_ridge_eps=gmpe_ridge_eps,
                        mlp_ratio=mlp_ratio,
                    )
                )
                block_counter += 1
            self.enc_stages.append(blocks)
            if st < num_stages - 1:
                self.pools.append(
                    SerializedStridePool(
                        enc_channels[st],
                        enc_channels[st + 1],
                        min_scale=voxel_size_m * (2 ** (st + 1)),
                    )
                )

        self.unpools = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for st in range(num_stages - 2, -1, -1):
            cur_voxel = voxel_size_m * (2 ** st)
            self.unpools.append(SerializedUnpool(enc_channels[st + 1], enc_channels[st]))
            order = self.orders[block_counter % len(self.orders)]
            self.dec_stages.append(
                PTv3Block(
                    channels=enc_channels[st],
                    num_heads=enc_num_heads[st],
                    order=order,
                    voxel_size_m=cur_voxel,
                    patch_size=patch_size,
                    enable_gmpe=enable_gmpe,
                    gmpe_embed_dim=gmpe_embed_dim,
                    gmpe_ridge_eps=gmpe_ridge_eps,
                    mlp_ratio=mlp_ratio,
                )
            )
            block_counter += 1

        self.seg_head = nn.Sequential(
            nn.LayerNorm(enc_channels[0]),
            nn.Linear(enc_channels[0], num_classes),
        )

    def forward(
        self,
        xyz: torch.Tensor,
        rgb: torch.Tensor,
        scale: torch.Tensor | None = None,
        quat: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning 6-class per-primitive logits.

        Accepts either (B, N, 3) batched inputs or (N, 3) single-cloud inputs.
        """
        squeeze_batch = xyz.dim() == 2
        if squeeze_batch:
            xyz = xyz.unsqueeze(0)
            rgb = rgb.unsqueeze(0)
            if scale is not None:
                scale = scale.unsqueeze(0)
            if quat is not None:
                quat = quat.unsqueeze(0)
            if valid_mask is not None:
                valid_mask = valid_mask.unsqueeze(0)

        bsz, n_pts, _ = xyz.shape
        if scale is None:
            scale = torch.full((bsz, n_pts, 3), self.voxel_size_m, device=xyz.device, dtype=xyz.dtype)
        if quat is None:
            quat = torch.zeros((bsz, n_pts, 4), device=xyz.device, dtype=xyz.dtype)
            quat[..., 0] = 1.0

        # Normalize local XYZ around scene centroid while keeping XYZ+RGB 6D input
        xyz_centered = xyz - xyz.mean(dim=1, keepdim=True)
        feat = self.stem(torch.cat([xyz_centered, rgb], dim=-1))

        p_cur, s_cur, q_cur = xyz, scale, quat
        skips: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]] = []

        for st, blocks in enumerate(self.enc_stages):
            stage_mask = valid_mask if st == 0 else None
            for blk in blocks:
                feat = blk(feat, p_cur, s_cur, q_cur, valid_mask=stage_mask)
            if st < len(self.pools):
                x_skip, p_skip, s_skip, q_skip = feat, p_cur, s_cur, q_cur
                feat, p_cur, s_cur, q_cur, pool_ctx = self.pools[st](
                    feat, p_cur, s_cur, q_cur, voxel_size_m=self.voxel_size_m * (2 ** st)
                )
                skips.append((x_skip, p_skip, s_skip, q_skip, pool_ctx))

        for dec_idx, (unpool, dec_blk) in enumerate(zip(self.unpools, self.dec_stages)):
            x_skip, p_skip, s_skip, q_skip, pool_ctx = skips[-(dec_idx + 1)]
            feat = unpool(feat, x_skip, pool_ctx)
            feat = dec_blk(feat, p_skip, s_skip, q_skip)

        logits = self.seg_head(feat)
        return logits.squeeze(0) if squeeze_batch else logits

    def count_parameters(self) -> int:
        """Total learnable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_gs_ptv3_variant(
    variant: str = "M3",
    preset: str = "lite",
    class_freqs: list[float] | None = None,
    cfg: dict | None = None,
) -> tuple[GSPTv3, OpacityWeightedConfidenceLoss]:
    """Construct any 2x2 factorial variant (M0, M1, M2, M3) with matched criterion.

    Variants:
      - M0: PTv3 (Base)   -> GM-PE OFF, OWCL OFF
      - M1: PTv3 + GM-PE  -> GM-PE ON,  OWCL OFF
      - M2: PTv3 + OWCL   -> GM-PE OFF, OWCL ON
      - M3: GS-PTv3 Full  -> GM-PE ON,  OWCL ON
    """
    variant_map = {
        "M0": (False, False),
        "M1": (True, False),
        "M2": (False, True),
        "M3": (True, True),
    }
    key = variant.upper()
    if key not in variant_map:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of M0, M1, M2, M3.")
    enable_gmpe, use_owcl = variant_map[key]

    seg_cfg = (cfg or {}).get("segmentation", {})
    num_classes = int(seg_cfg.get("num_classes", 6))
    voxel_size = float(seg_cfg.get("voxel_size_m", 0.10))
    eps = float(seg_cfg.get("gmpe_ridge_eps", 1e-4))
    embed_dim = int(seg_cfg.get("gmpe_embed_dim", 64))
    log_offset = float(seg_cfg.get("owcl_log_offset", 1.2))
    detach_alpha = bool(seg_cfg.get("owcl_detach_opacity", True))
    patch_size = int(seg_cfg.get("patch_size", 64))
    orders = tuple(seg_cfg.get("serialization_orders", ("z", "z-trans", "hilbert", "hilbert-trans")))

    if preset == "paper":
        # Full ~11.8M capacity matching Table 5 & Table 6
        enc_channels = (64, 128, 256, 512)
        enc_depths = (2, 2, 4, 2)
        enc_heads = (4, 8, 16, 32)
        mlp_ratio = 2.0
    elif preset == "lite":
        enc_channels = tuple(seg_cfg.get("enc_channels", (32, 64, 128, 256)))
        enc_depths = tuple(seg_cfg.get("enc_depths", (1, 1, 1, 1)))
        enc_heads = tuple(seg_cfg.get("enc_num_heads", (2, 4, 8, 16)))
        mlp_ratio = 2.0
    else:
        raise ValueError(f"Unknown preset '{preset}'. Choose 'lite' or 'paper'.")

    model = GSPTv3(
        num_classes=num_classes,
        enc_channels=enc_channels,
        enc_depths=enc_depths,
        enc_num_heads=enc_heads,
        patch_size=patch_size,
        voxel_size_m=voxel_size,
        enable_gmpe=enable_gmpe,
        gmpe_embed_dim=embed_dim,
        gmpe_ridge_eps=eps,
        serialization_orders=orders,
        mlp_ratio=mlp_ratio,
    )
    criterion = OpacityWeightedConfidenceLoss(
        class_freqs=class_freqs,
        num_classes=num_classes,
        log_offset=log_offset,
        use_owcl=use_owcl,
        detach_opacity=detach_alpha,
    )
    return model, criterion
