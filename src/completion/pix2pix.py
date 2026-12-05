"""Pix2Pix conditional GAN baseline for structural topology completion (Eq. (6)).

Architecture (Section 3.4.2):
  - Symmetric multi-scale U-Net generator G downsampling 512x512 -> 32x32
    via 4 downsampling stages with 4 skip connections.
  - Shared PatchGAN discriminator D evaluating realism across Np x Np local patches.
  - Minimax cGAN + L1 loss: L_cGAN(G, D) + lambda_L1 * L_L1(G).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _UNetDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, normalize: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=not normalize)
        ]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UNetUp(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)


class Pix2PixUNetGenerator(nn.Module):
    """Symmetric 4-skip U-Net generator (512 -> 256 -> 128 -> 64 -> 32 bottleneck)."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        c = base_channels
        # 4 downsampling stages (512->256->128->64->32), yielding 4 skip connections
        self.down1 = _UNetDown(in_channels, c, normalize=False)     # /2  (256) - skip 1
        self.down2 = _UNetDown(c, c * 2)                             # /4  (128) - skip 2
        self.down3 = _UNetDown(c * 2, c * 4)                         # /8  (64)  - skip 3
        self.down4 = _UNetDown(c * 4, c * 8)                         # /16 (32)  - bottleneck / skip 4

        self.bottleneck = nn.Sequential(
            nn.Conv2d(c * 8, c * 8, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(c * 8),
            nn.ReLU(inplace=True),
        )

        # Symmetric decoder with 4 skip connections
        self.up3 = _UNetUp(c * 8, c * 4, dropout=0.2)  # concat with d3 -> 8c
        self.up2 = _UNetUp(c * 8, c * 2)               # concat with d2 -> 4c
        self.up1 = _UNetUp(c * 4, c)                   # concat with d1 -> 2c
        self.final = nn.Sequential(
            nn.ConvTranspose2d(c * 2, out_channels, kernel_size=4, stride=2, padding=1),
        )

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        b = self.bottleneck(d4)
        # Skip 4 fuses bottleneck with d4 before decoding back through skips 3, 2, 1
        b = b + d4
        u3 = self.up3(b, d3)
        u2 = self.up2(u3, d2)
        u1 = self.up1(u2, d1)
        return self.final(u1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return mutually exclusive 4-channel class probabilities G(x)."""
        return F.softmax(self.forward_logits(x), dim=1)


class PatchGANDiscriminator(nn.Module):
    """Shared PatchGAN discriminator scoring N_p x N_p local patches on (x, y) vs (x, G(x))."""

    def __init__(self, in_channels: int = 8, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 4, c * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(c * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor, target_or_fake: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, target_or_fake], dim=1))


class Pix2PixModel(nn.Module):
    """Complete Eq. (6) cGAN + L1 wrapper for structural map completion."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        base_channels: int = 32,
        lambda_l1: float = 100.0,
    ) -> None:
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.generator = Pix2PixUNetGenerator(in_channels, out_channels, base_channels)
        self.discriminator = PatchGANDiscriminator(in_channels + out_channels, base_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.generator(x)

    def discriminator_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute L_D = -0.5 * (E[ln D(x, y)] + E[ln(1 - D(x, G(x)))]) via BCEWithLogits."""
        with torch.no_grad():
            fake = self.generator(x)
        pred_real = self.discriminator(x, y)
        pred_fake = self.discriminator(x, fake)
        loss_real = F.binary_cross_entropy_with_logits(pred_real, torch.ones_like(pred_real))
        loss_fake = F.binary_cross_entropy_with_logits(pred_fake, torch.zeros_like(pred_fake))
        return 0.5 * (loss_real + loss_fake)

    def generator_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute Eq. (6) generator loss: L_cGAN(G, D) + lambda_L1 * L_L1(G)."""
        fake = self.generator(x)
        pred_fake = self.discriminator(x, fake)
        loss_adv = F.binary_cross_entropy_with_logits(pred_fake, torch.ones_like(pred_fake))
        loss_l1 = F.l1_loss(fake, y)
        total = loss_adv + self.lambda_l1 * loss_l1
        return total, {
            "loss_g_total": float(total.item()),
            "loss_adv": float(loss_adv.item()),
            "loss_l1": float(loss_l1.item()),
        }
