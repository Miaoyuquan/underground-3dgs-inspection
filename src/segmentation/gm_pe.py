"""Gaussian-Manifold Positional Encoding (GM-PE) implementing Eq. (3) & Algorithm 1.

Paper reference: Section 3.3.1, Eq. (3), Algorithm 1.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def quaternion_to_rotation_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Step 1 of Algorithm 1: Normalize q_i and map to SO(3) rotation matrix R_i.

    Args:
        quat: Quaternion tensor of shape (..., 4) ordered as (w, x, y, z).

    Returns:
        Rotation matrices of shape (..., 3, 3) with det(R) = +1.
    """
    q = quat.float()
    norm = torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(1e-12)
    q_hat = q / norm
    w, x, y, z = q_hat.unbind(dim=-1)

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)

    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)

    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    return torch.stack([r00, r01, r02, r10, r11, r12, r20, r21, r22], dim=-1).reshape(
        *q.shape[:-1], 3, 3
    )


def assemble_regularized_precision(
    scale: torch.Tensor,
    quat: torch.Tensor,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Steps 1-3 of Algorithm 1: Assemble Sigma_i, regularize, and invert.

    Sigma_i = R_i S_i S_i^T R_i^T,
    Sigma_tilde_i = Sigma_i + eps * I_3,
    precision = Sigma_tilde_i^{-1}.

    Args:
        scale: Positive Gaussian scale vector s_i of shape (..., 3).
        quat: Rotation quaternion q_i of shape (..., 4).
        eps: Ridge regularization constant > 0 (default 1e-4).

    Returns:
        Tuple (Sigma_tilde, Sigma_tilde_inv), each of shape (..., 3, 3) in float32.
    """
    if eps <= 0.0:
        raise ValueError(f"Ridge regularization eps must be > 0, got {eps}.")

    rot = quaternion_to_rotation_matrix(quat).double()  # (..., 3, 3)
    s_pos = scale.double().clamp_min(1e-7)  # strictly positive S_i
    # R_i * diag(s_i)
    rs = rot * s_pos.unsqueeze(-2)
    sigma = torch.matmul(rs, rs.transpose(-1, -2))

    eye = torch.eye(3, device=sigma.device, dtype=torch.float64)
    sigma_tilde = sigma + eps * eye
    sigma_tilde_inv = torch.linalg.inv(sigma_tilde)
    return sigma_tilde.float(), sigma_tilde_inv.float()


def compute_patch_mahalanobis(
    p_query: torch.Tensor,
    s_query: torch.Tensor,
    q_query: torch.Tensor,
    p_neighbors: torch.Tensor,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Steps 4-7 of Algorithm 1 & Eq. (3) within serialized attention patches.

    Computes for each query i and neighbor j in N_patch(i):
      dp_ij = p_i - p_j
      q_ij  = dp_ij^T Sigma_tilde_i^{-1} dp_ij  (asymmetric squared Mahalanobis)
      f_ij  = [q_ij, dp_ij^T]^T in R^4

    Args:
        p_query: Query centers of shape (P, K, 3) or (N, 3).
        s_query: Query scales of shape (P, K, 3) or (N, 3).
        q_query: Query quaternions of shape (P, K, 4) or (N, 4).
        p_neighbors: Neighbor centers of shape (P, K, 3) (all-to-all in patch)
            or (..., M, 3) (explicit neighbor list for each query).
        eps: Ridge regularization constant > 0.

    Returns:
        Tuple (q_ij, dp_ij, f_ij, sigma_tilde_inv):
          - q_ij: (..., K_nbr) non-negative asymmetric Mahalanobis distances
          - dp_ij: (..., K_nbr, 3) relative displacements p_i - p_j
          - f_ij: (..., K_nbr, 4) concatenated [q_ij, dp_ij]
          - sigma_tilde_inv: (..., 3, 3) precision tensors
    """
    _, sigma_tilde_inv = assemble_regularized_precision(s_query, q_query, eps=eps)

    if p_neighbors.shape == p_query.shape and p_query.dim() == 3:
        # All-pairs within each patch: (P, K_q, K_k, 3)
        dp_ij = p_query.float().unsqueeze(2) - p_neighbors.float().unsqueeze(1)
        # q_ij = dp_ij^T Sigma_tilde_i^{-1} dp_ij
        tmp = torch.einsum("pkij,pkqj->pkqi", sigma_tilde_inv, dp_ij)
        q_ij = torch.einsum("pkqi,pkqi->pkq", dp_ij, tmp).clamp_min(0.0)
    else:
        # Explicit neighbors (..., M, 3) for each query (..., 3)
        dp_ij = p_query.float().unsqueeze(-2) - p_neighbors.float()
        tmp = torch.einsum("...ij,...mj->...mi", sigma_tilde_inv, dp_ij)
        q_ij = torch.einsum("...mi,...mi->...m", dp_ij, tmp).clamp_min(0.0)

    f_ij = torch.cat([q_ij.unsqueeze(-1), dp_ij], dim=-1)
    return q_ij, dp_ij, f_ij, sigma_tilde_inv


class GaussianManifoldPE(nn.Module):
    """Gaussian-Manifold Positional Encoding (GM-PE) module for serialized patch attention.

    Implements Eq. (3) & Algorithm 1 and projects PE_ij in R^{d_pe} to per-head
    attention bias logits for GM-Attn.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.eps = eps

        self.mlp = nn.Sequential(
            nn.Linear(4, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.to_head_bias = nn.Linear(embed_dim, num_heads)

    def forward_features(
        self,
        p_query: torch.Tensor,
        s_query: torch.Tensor,
        q_query: torch.Tensor,
        p_neighbors: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (PE_ij, q_ij) from Algorithm 1."""
        q_ij, _, f_ij, _ = compute_patch_mahalanobis(
            p_query=p_query,
            s_query=s_query,
            q_query=q_query,
            p_neighbors=p_neighbors,
            eps=self.eps,
        )
        pe_ij = self.mlp(f_ij.to(self.mlp[0].weight.dtype))
        return pe_ij, q_ij

    def forward(
        self,
        p_patch: torch.Tensor,
        s_patch: torch.Tensor,
        q_patch: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-head attention biases (P, num_heads, K, K) for patch attention."""
        pe_ij, _ = self.forward_features(p_patch, s_patch, q_patch, p_patch)
        bias = self.to_head_bias(pe_ij)  # (P, K, K, H)
        return bias.permute(0, 3, 1, 2).contiguous()


class EuclideanRelativePE(nn.Module):
    """Isotropic Euclidean relative positional encoding baseline: PE_ij^Euc = MLP(p_i - p_j)."""

    def __init__(self, embed_dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp = nn.Sequential(
            nn.Linear(3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.to_head_bias = nn.Linear(embed_dim, num_heads)

    def forward(self, p_patch: torch.Tensor) -> torch.Tensor:
        """Compute isotropic attention biases (P, num_heads, K, K)."""
        dp_ij = (p_patch.unsqueeze(2) - p_patch.unsqueeze(1)).to(self.mlp[0].weight.dtype)
        pe_ij = self.mlp(dp_ij)
        bias = self.to_head_bias(pe_ij)
        return bias.permute(0, 3, 1, 2).contiguous()
