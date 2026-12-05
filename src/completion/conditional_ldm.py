"""Conditional Latent Diffusion Model (LDM) for structural topology completion (Eq. (7)).

Implements Section 3.4.2:
  - Autoencoder / VAE wrapper with 8x spatial downsample and 3-channel RGB palette codec
  - Channel-concatenated latent conditioning c = E(x) (no text encoder)
  - T = 1000 forward Gaussian diffusion schedule q(z_t | z_0)
  - Denoising U-Net eps_theta(z_t, t, E(x)) minimizing Eq. (7)
  - Deterministic DDIM sampler (50 steps, eta = 0.0)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .orthographic_projection import decode_rgb_to_classes, encode_classes_to_rgb


class _VAEResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class StructuralMapVAE(nn.Module):
    """Lightweight standalone VAE with exact 8x spatial downsampling (512->64)."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 4,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c = base_channels
        self.latent_channels = latent_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, c, kernel_size=3, padding=1),
            _VAEResBlock(c),
            nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1),  # /2
            _VAEResBlock(c * 2),
            nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1),  # /4
            _VAEResBlock(c * 4),
            nn.Conv2d(c * 4, c * 4, kernel_size=4, stride=2, padding=1),  # /8
            _VAEResBlock(c * 4),
            nn.GroupNorm(8, c * 4),
            nn.SiLU(),
            nn.Conv2d(c * 4, latent_channels * 2, kernel_size=3, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, c * 4, kernel_size=3, padding=1),
            _VAEResBlock(c * 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 4, c * 4, kernel_size=3, padding=1),
            _VAEResBlock(c * 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 4, c * 2, kernel_size=3, padding=1),
            _VAEResBlock(c * 2),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(c * 2, c, kernel_size=3, padding=1),
            _VAEResBlock(c),
            nn.GroupNorm(min(8, c), c),
            nn.SiLU(),
            nn.Conv2d(c, in_channels, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def encode(self, x_rgb: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        moments = self.encoder(x_rgb)
        mu, logvar = torch.chunk(moments, 2, dim=1)
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar.clamp(-20.0, 10.0))
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def reconstruction_loss(self, x_rgb: torch.Tensor, kl_weight: float = 1e-6) -> torch.Tensor:
        moments = self.encoder(x_rgb)
        mu, logvar = torch.chunk(moments, 2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-20.0, 10.0))
        z = mu + std * torch.randn_like(std)
        recon = self.decoder(z)
        rec_loss = F.mse_loss(recon, x_rgb)
        kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        return rec_loss + kl_weight * kl


def _sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=timesteps.device, dtype=torch.float32) / max(half, 1)
    )
    args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _TimeCondResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(min(8, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class _SelfAttention2d(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).view(b, c, h * w).transpose(1, 2)
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return x + out.transpose(1, 2).view(b, c, h, w)


class ConditionalDiffusionUNet(nn.Module):
    """Denoising U-Net eps_theta(z_t, t, E(x)) with concatenated map conditioning."""

    def __init__(
        self,
        latent_channels: int = 4,
        cond_channels: int = 4,
        base_channels: int = 64,
        time_emb_dim: int = 128,
    ) -> None:
        super().__init__()
        c = base_channels
        self.time_emb_dim = time_emb_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )

        # Concatenate z_t and c = E(x) along channels (no text encoder)
        self.in_conv = nn.Conv2d(latent_channels + cond_channels, c, kernel_size=3, padding=1)

        self.enc1 = _TimeCondResBlock(c, c, time_emb_dim)
        self.down1 = nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1)
        self.enc2 = _TimeCondResBlock(c * 2, c * 2, time_emb_dim)
        self.down2 = nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1)

        self.mid1 = _TimeCondResBlock(c * 4, c * 4, time_emb_dim)
        self.mid_attn = _SelfAttention2d(c * 4, num_heads=4)
        self.mid2 = _TimeCondResBlock(c * 4, c * 4, time_emb_dim)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = _TimeCondResBlock(c * 4 + c * 2, c * 2, time_emb_dim)
        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = _TimeCondResBlock(c * 2 + c, c, time_emb_dim)

        self.out_norm = nn.GroupNorm(min(8, c), c)
        self.out_conv = nn.Conv2d(c, latent_channels, kernel_size=3, padding=1)

    def forward(
        self,
        z_t: torch.Tensor,
        timesteps: torch.Tensor,
        cond_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Predict added Gaussian noise eps_theta(z_t, t, c)."""
        t_emb = self.time_mlp(_sinusoidal_timestep_embedding(timesteps, self.time_emb_dim))
        h0 = self.in_conv(torch.cat([z_t, cond_latent], dim=1))
        e1 = self.enc1(h0, t_emb)
        e2 = self.enc2(self.down1(e1), t_emb)
        m = self.mid1(self.down2(e2), t_emb)
        m = self.mid_attn(m)
        m = self.mid2(m, t_emb)

        d2 = self.up2(m)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="nearest")
        d2 = self.dec2(torch.cat([d2, e2], dim=1), t_emb)

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="nearest")
        d1 = self.dec1(torch.cat([d1, e1], dim=1), t_emb)
        return self.out_conv(F.silu(self.out_norm(d1)))


class ConditionalLDM(nn.Module):
    """Complete Conditional LDM implementing Eq. (7) and deterministic DDIM sampling."""

    def __init__(
        self,
        vae: StructuralMapVAE | None = None,
        unet: ConditionalDiffusionUNet | None = None,
        timesteps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = "scaled_linear",
    ) -> None:
        super().__init__()
        self.vae = vae if vae is not None else StructuralMapVAE()
        self.unet = unet if unet is not None else ConditionalDiffusionUNet()
        self.timesteps = int(timesteps)

        if beta_schedule == "scaled_linear":
            betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, self.timesteps, dtype=torch.float64) ** 2
        elif beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, self.timesteps, dtype=torch.float64)
        else:
            raise ValueError(f"Unsupported beta_schedule '{beta_schedule}'")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float())

    def encode_map(self, map_or_onehot: torch.Tensor) -> torch.Tensor:
        """Encode 4-class map/one-hot via 3ch RGB palette into VAE latent space."""
        rgb = encode_classes_to_rgb(map_or_onehot, value_range=(-1.0, 1.0))
        return self.vae.encode(rgb, deterministic=True)

    def decode_latent_to_map(self, z_0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode latent z_0 -> RGB [-1, 1] -> discrete classes (B, H, W) & one-hot (B, 4, H, W)."""
        rgb = self.vae.decode(z_0)
        cls_idx, one_hot = decode_rgb_to_classes(rgb, value_range=(-1.0, 1.0))
        return rgb, cls_idx, one_hot

    def q_sample(
        self,
        z_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion q(z_t | z_0): z_t = sqrt(alpha_bar_t) z_0 + sqrt(1 - alpha_bar_t) eps."""
        if noise is None:
            noise = torch.randn_like(z_0)
        s_ab = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        s_omab = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        z_t = s_ab * z_0 + s_omab * noise
        return z_t, noise

    def compute_loss(
        self,
        x_map: torch.Tensor,
        y_map: torch.Tensor,
        freeze_vae: bool = True,
    ) -> torch.Tensor:
        """Compute Eq. (7): E[ || eps - eps_theta(z_t, t, E(x)) ||_2^2 ]."""
        if freeze_vae:
            with torch.no_grad():
                c = self.encode_map(x_map)
                z_0 = self.encode_map(y_map)
        else:
            c = self.encode_map(x_map)
            z_0 = self.encode_map(y_map)

        bsz = z_0.shape[0]
        t = torch.randint(0, self.timesteps, (bsz,), device=z_0.device, dtype=torch.long)
        z_t, eps = self.q_sample(z_0, t)
        eps_pred = self.unet(z_t, t, c)
        return F.mse_loss(eps_pred, eps)

    @torch.no_grad()
    def ddim_sample(
        self,
        x_map: torch.Tensor,
        num_steps: int = 50,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Deterministic DDIM reverse sampling (default 50 steps, eta=0.0)."""
        self.eval()
        c = self.encode_map(x_map)
        z_t = torch.randn(c.shape, device=c.device, dtype=c.dtype, generator=generator)

        # Uniform descending timestep schedule from T-1 down to 0
        step_indices = torch.linspace(self.timesteps - 1, 0, num_steps, dtype=torch.long, device=c.device)

        for idx in range(len(step_indices)):
            t_cur = int(step_indices[idx].item())
            t_prev = int(step_indices[idx + 1].item()) if idx + 1 < len(step_indices) else -1

            t_batch = torch.full((c.shape[0],), t_cur, device=c.device, dtype=torch.long)
            eps_pred = self.unet(z_t, t_batch, c)

            alpha_bar_t = self.alphas_cumprod[t_cur]
            sqrt_ab_t = torch.sqrt(alpha_bar_t)
            sqrt_omab_t = torch.sqrt(1.0 - alpha_bar_t)

            # Predict x0 / z0
            pred_z0 = (z_t - sqrt_omab_t * eps_pred) / sqrt_ab_t.clamp_min(1e-8)

            if t_prev < 0:
                z_t = pred_z0
                break

            alpha_bar_prev = self.alphas_cumprod[t_prev]
            sigma_t = (
                eta
                * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t).clamp_min(1e-8))
                * torch.sqrt((1.0 - alpha_bar_t / alpha_bar_prev.clamp_min(1e-8)).clamp_min(0.0))
            )
            dir_xt = torch.sqrt((1.0 - alpha_bar_prev - sigma_t ** 2).clamp_min(0.0)) * eps_pred
            if eta > 0.0:
                noise = torch.randn(z_t.shape, device=z_t.device, dtype=z_t.dtype, generator=generator)
            else:
                noise = 0.0
            z_t = torch.sqrt(alpha_bar_prev) * pred_z0 + dir_xt + sigma_t * noise

        rgb_pred, cls_pred, onehot_pred = self.decode_latent_to_map(z_t)
        return cls_pred, onehot_pred, rgb_pred
