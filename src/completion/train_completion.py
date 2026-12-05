"""Training & 4-class / 8-cell macro-mean evaluation CLI for Pix2Pix and Conditional LDM.

Matches Section 3.5 (Adam lr=1e-4, cross-space split) & Section 3.6 / Table S2.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch

from src import load_config
from .conditional_ldm import ConditionalDiffusionUNet, ConditionalLDM, StructuralMapVAE
from .orthographic_projection import augment_floorplan_pair, encode_classes_to_rgb
from .pix2pix import Pix2PixModel


@dataclass
class CompletionMetrics:
    """Four-class structural topology completion evaluation (Section 3.6 & Table S2)."""

    iou_per_class: np.ndarray  # [Background, Column, Beam, Joint]
    miou: float


def compute_completion_metrics(
    pred_classes: np.ndarray | torch.Tensor,
    target_classes: np.ndarray | torch.Tensor,
    num_classes: int = 4,
) -> CompletionMetrics:
    """Compute per-class IoU across Background, Column, Beam, Joint and unweighted mIoU."""
    p = np.asarray(pred_classes.detach().cpu() if isinstance(pred_classes, torch.Tensor) else pred_classes, dtype=np.int64).reshape(-1)
    t = np.asarray(target_classes.detach().cpu() if isinstance(target_classes, torch.Tensor) else target_classes, dtype=np.int64).reshape(-1)

    cm = np.bincount(num_classes * t + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
    present = (tp + fn) > 0
    miou = float(iou[present].mean()) if np.any(present) else 0.0
    return CompletionMetrics(iou_per_class=iou, miou=miou)


def evaluate_8cell_macro_mean(
    space3_metrics: CompletionMetrics,
    space4_metrics: CompletionMetrics,
) -> float:
    """Compute 8-cell macro-mean IoU across 4 classes x 2 unseen spaces (Table S2)."""
    cells = np.concatenate([space3_metrics.iou_per_class, space4_metrics.iou_per_class])
    return float(np.mean(cells))


def train_completion_model(
    model_type: str,
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    val_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None,
    epochs: int = 10,
    lr: float = 1e-4,
    lambda_l1: float = 100.0,
    diffusion_timesteps: int = 1000,
    ddim_steps: int = 50,
    ddim_eta: float = 0.0,
    device: str | torch.device = "cpu",
    seed: int = 42,
    vae_pretrain_epochs: int = 5,
) -> dict:
    """Train Pix2Pix or Conditional LDM on (x_onehot, y_onehot) pairs and evaluate mIoU."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    x_tensors = [torch.from_numpy(x).permute(2, 0, 1).float() for x, _ in train_pairs]
    y_tensors = [torch.from_numpy(y).permute(2, 0, 1).float() for _, y in train_pairs]

    if model_type.lower() == "pix2pix":
        model = Pix2PixModel(in_channels=4, out_channels=4, base_channels=32, lambda_l1=lambda_l1).to(dev)
        opt_g = torch.optim.Adam(model.generator.parameters(), lr=lr, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
        last_loss = 0.0
        for _ in range(epochs):
            for xb, yb in zip(x_tensors, y_tensors):
                xb = xb.unsqueeze(0).to(dev)
                yb = yb.unsqueeze(0).to(dev)
                opt_d.zero_grad(set_to_none=True)
                loss_d = model.discriminator_loss(xb, yb)
                loss_d.backward()
                opt_d.step()

                opt_g.zero_grad(set_to_none=True)
                loss_g, _ = model.generator_loss(xb, yb)
                loss_g.backward()
                opt_g.step()
                last_loss = float(loss_g.item())

        metrics = None
        if val_pairs:
            model.eval()
            preds, tgts = [], []
            with torch.no_grad():
                for xv, yv in val_pairs:
                    xt = torch.from_numpy(xv).permute(2, 0, 1).float().unsqueeze(0).to(dev)
                    prob = model(xt)
                    preds.append(prob.argmax(dim=1).squeeze(0).cpu().numpy())
                    tgts.append(yv.argmax(axis=-1))
            metrics = compute_completion_metrics(np.stack(preds), np.stack(tgts))

        return {"model_type": "pix2pix", "model": model, "last_loss": last_loss, "val_metrics": metrics}

    elif model_type.lower() == "ldm":
        vae = StructuralMapVAE(in_channels=3, latent_channels=4, base_channels=24).to(dev)
        unet = ConditionalDiffusionUNet(latent_channels=4, cond_channels=4, base_channels=32, time_emb_dim=64).to(dev)
        ldm = ConditionalLDM(vae=vae, unet=unet, timesteps=diffusion_timesteps).to(dev)

        # Brief VAE warmup so palette encode/decode is accurate
        opt_vae = torch.optim.Adam(ldm.vae.parameters(), lr=1e-3)
        for _ in range(vae_pretrain_epochs):
            for xb, yb in zip(x_tensors, y_tensors):
                for map_t in (xb, yb):
                    rgb = encode_classes_to_rgb(map_t.unsqueeze(0).to(dev))
                    opt_vae.zero_grad(set_to_none=True)
                    v_loss = ldm.vae.reconstruction_loss(rgb)
                    v_loss.backward()
                    opt_vae.step()

        opt_unet = torch.optim.Adam(ldm.unet.parameters(), lr=lr)
        last_loss = 0.0
        for _ in range(epochs):
            for xb, yb in zip(x_tensors, y_tensors):
                opt_unet.zero_grad(set_to_none=True)
                loss = ldm.compute_loss(xb.unsqueeze(0).to(dev), yb.unsqueeze(0).to(dev), freeze_vae=True)
                loss.backward()
                opt_unet.step()
                last_loss = float(loss.item())

        metrics = None
        if val_pairs:
            preds, tgts = [], []
            gen = torch.Generator(device=dev).manual_seed(seed)
            for xv, yv in val_pairs:
                xt = torch.from_numpy(xv).permute(2, 0, 1).float().unsqueeze(0).to(dev)
                cls_pred, _, _ = ldm.ddim_sample(xt, num_steps=ddim_steps, eta=ddim_eta, generator=gen)
                preds.append(cls_pred.squeeze(0).cpu().numpy())
                tgts.append(yv.argmax(axis=-1))
            metrics = compute_completion_metrics(np.stack(preds), np.stack(tgts))

        return {"model_type": "ldm", "model": ldm, "last_loss": last_loss, "val_metrics": metrics}

    else:
        raise ValueError(f"Unsupported model_type '{model_type}'. Choose 'pix2pix' or 'ldm'.")


def _make_synthetic_floorplan_pair(size: int = 128, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y_cls = np.zeros((size, size), dtype=np.int64)
    # Draw regular beams & joints
    for r in (size // 4, 3 * size // 4):
        y_cls[r - 2 : r + 3, size // 6 : 5 * size // 6] = 2
    for c in (size // 4, size // 2, 3 * size // 4):
        y_cls[size // 6 : 5 * size // 6, c - 2 : c + 3] = 2
    for r in (size // 4, 3 * size // 4):
        for c in (size // 4, size // 2, 3 * size // 4):
            y_cls[r - 3 : r + 4, c - 3 : c + 4] = 3
            y_cls[r + 5 : r + 10, c - 2 : c + 3] = 1
    y_oh = np.eye(4, dtype=np.float32)[y_cls]
    x_oh, y_oh = augment_floorplan_pair(y_oh, y_oh, seed=int(rng.integers(0, 10000)), num_occlusions=2)
    return x_oh, y_oh


def main() -> None:
    parser = argparse.ArgumentParser(description="Pix2Pix / Conditional LDM Completion CLI")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model", choices=["pix2pix", "ldm"], default="ldm")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    comp = cfg["completion"]
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)

    if args.synthetic_smoke:
        pairs = [_make_synthetic_floorplan_pair(size=128, seed=42 + i) for i in range(2)]
        res = train_completion_model(
            model_type=args.model,
            train_pairs=pairs,
            val_pairs=pairs[:1],
            epochs=args.epochs,
            lr=comp["lr"],
            lambda_l1=comp["pix2pix_lambda_l1"],
            diffusion_timesteps=comp["diffusion_timesteps"],
            ddim_steps=comp["ddim_steps"],
            ddim_eta=comp["ddim_eta"],
            device=dev,
        )
        m = res["val_metrics"]
        print(f"[{args.model.upper()}] loss={res['last_loss']:.4f} | val mIoU={m.miou*100:.2f}%")
    else:
        print("Pass --synthetic-smoke for self-contained verification or supply dataset pairs.")


if __name__ == "__main__":
    main()
