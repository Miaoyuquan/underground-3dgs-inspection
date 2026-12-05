"""Training, within-space 50/50 & cross-space evaluation CLI for GS-PTv3 (M0-M3).

Matches Section 3.5 (AdamW lr=0.01, wd=0.05, OneCycleLR warmup=0.05) and
Section 3.6 / 5.2.2 (6-class IoU, Acc/Recall, derived Precision identity).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import torch

from src import load_config
from src.reconstruction.colmap_3dgs_pipeline import GaussianCloud
from .gs_ptv3 import build_gs_ptv3_variant
from .serialization import spherical_crop_cloud, voxelize_gaussians


@dataclass
class SegmentationMetrics:
    """Six-class semantic segmentation evaluation summary (Section 3.6)."""

    iou_per_class: np.ndarray
    acc_per_class: np.ndarray
    precision_per_class: np.ndarray
    derived_precision_per_class: np.ndarray
    miou: float
    macc: float
    confusion_matrix: np.ndarray


def compute_derived_precision(iou: np.ndarray | float, acc: np.ndarray | float) -> np.ndarray | float:
    """Exact algebraic identity from Section 5.2.2:
    Precision_c = (IoU_c^{-1} - Acc_c^{-1} + 1)^{-1} (proportions in (0, 1]).
    """
    iou_arr = np.asarray(iou, dtype=np.float64)
    acc_arr = np.asarray(acc, dtype=np.float64)
    denom = np.where((iou_arr > 0) & (acc_arr > 0), (1.0 / np.maximum(iou_arr, 1e-12)) - (1.0 / np.maximum(acc_arr, 1e-12)) + 1.0, np.inf)
    prec = np.where(np.isfinite(denom) & (denom > 0), 1.0 / denom, 0.0)
    return float(prec) if np.ndim(iou) == 0 else prec


def compute_factorial_synergy(s_m0: float, s_m1: float, s_m2: float, s_m3: float) -> float:
    """Compute 2x2 factorial interaction Delta_syn = (M3 - M0) - [(M1 - M0) + (M2 - M0)]."""
    return float((s_m3 - s_m0) - ((s_m1 - s_m0) + (s_m2 - s_m0)))


def compute_segmentation_metrics(
    preds: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    num_classes: int = 6,
) -> SegmentationMetrics:
    """Compute per-class IoU, Recall (Acc), Precision, mIoU, and mAcc."""
    p = np.asarray(preds.detach().cpu() if isinstance(preds, torch.Tensor) else preds, dtype=np.int64).reshape(-1)
    t = np.asarray(targets.detach().cpu() if isinstance(targets, torch.Tensor) else targets, dtype=np.int64).reshape(-1)

    valid = (t >= 0) & (t < num_classes)
    p = p[valid]
    t = t[valid]

    cm = np.bincount(num_classes * t + p, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp

    iou = np.divide(tp, tp + fp + fn, out=np.zeros_like(tp), where=(tp + fp + fn) > 0)
    acc = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    derived_prec = compute_derived_precision(iou, acc)

    present = (tp + fn) > 0
    miou = float(iou[present].mean()) if np.any(present) else 0.0
    macc = float(acc[present].mean()) if np.any(present) else 0.0

    return SegmentationMetrics(
        iou_per_class=iou,
        acc_per_class=acc,
        precision_per_class=prec,
        derived_precision_per_class=np.asarray(derived_prec, dtype=np.float64),
        miou=miou,
        macc=macc,
        confusion_matrix=cm,
    )


def split_within_space_midline(
    cloud: GaussianCloud,
    axis: int = 0,
) -> tuple[GaussianCloud, GaussianCloud]:
    """Within-space 50/50 geometric midline split (Section 3.5 / 4.1).

    Right 50% (coord >= midline) -> train; left 50% (coord < midline) -> val/test.
    """
    coords = cloud.xyz[:, axis]
    mid = 0.5 * (float(coords.min()) + float(coords.max()))
    train_idx = np.where(coords >= mid)[0]
    val_idx = np.where(coords < mid)[0]
    return cloud.subset(train_idx), cloud.subset(val_idx)


def split_cross_space(
    clouds_by_space: dict[str, GaussianCloud],
    train_spaces: tuple[str, ...] = ("Space1", "Space2"),
    test_spaces: tuple[str, ...] = ("Space3", "Space4"),
) -> tuple[list[GaussianCloud], list[GaussianCloud]]:
    """Cross-space split (e.g., Spaces 1-2 train, Spaces 3-4 test)."""
    train_list = [clouds_by_space[s] for s in train_spaces if s in clouds_by_space]
    test_list = [clouds_by_space[s] for s in test_spaces if s in clouds_by_space]
    return train_list, test_list


def _cloud_to_tensors(
    cloud: GaussianCloud,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    xyz = torch.from_numpy(cloud.xyz).to(device)
    rgb = torch.from_numpy(cloud.rgb).to(device)
    scale = torch.from_numpy(cloud.scale).to(device)
    quat = torch.from_numpy(cloud.quat).to(device)
    opacity = torch.from_numpy(cloud.opacity).to(device)
    labels = torch.from_numpy(cloud.labels if cloud.labels is not None else np.zeros(len(cloud), dtype=np.int64)).to(device)
    return xyz, rgb, scale, quat, opacity, labels


def train_segmentation_variant(
    train_clouds: list[GaussianCloud],
    val_clouds: list[GaussianCloud],
    variant: str = "M3",
    preset: str = "lite",
    epochs: int = 10,
    lr: float = 0.01,
    weight_decay: float = 0.05,
    warmup_ratio: float = 0.05,
    voxel_size_m: float = 0.10,
    max_crop_points: int = 25600,
    cfg: dict | None = None,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> dict:
    """Train and evaluate a GS-PTv3 / PTv3 ablation variant under AdamW + OneCycleLR."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    train_vox = [
        spherical_crop_cloud(voxelize_gaussians(c, voxel_size_m=voxel_size_m), max_points=max_crop_points, seed=seed + i)
        for i, c in enumerate(train_clouds)
    ]
    val_vox = [
        spherical_crop_cloud(voxelize_gaussians(c, voxel_size_m=voxel_size_m), max_points=max_crop_points, seed=seed + 100 + i)
        for i, c in enumerate(val_clouds)
    ]

    # Compute exact training split class counts for Eq. (4) weights
    num_classes = int((cfg or {}).get("segmentation", {}).get("num_classes", 6))
    counts = np.zeros(num_classes, dtype=np.float64)
    for c in train_vox:
        if c.labels is not None:
            valid = c.labels[(c.labels >= 0) & (c.labels < num_classes)]
            counts += np.bincount(valid, minlength=num_classes)

    model, criterion = build_gs_ptv3_variant(
        variant=variant,
        preset=preset,
        class_freqs=counts,
        cfg=cfg,
    )
    model.to(dev)
    criterion.to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(2, epochs * len(train_vox))
    # Prevent PyTorch OneCycleLR ZeroDivisionError when total_steps * warmup_ratio == 1.0
    effective_pct_start = (
        max(warmup_ratio, 2.0 / float(total_steps)) if total_steps < 40 else warmup_ratio
    )
    effective_pct_start = min(0.5, effective_pct_start)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=effective_pct_start,
    )

    best_miou = -1.0
    best_metrics: SegmentationMetrics | None = None
    best_state = None
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for cloud in train_vox:
            xyz, rgb, scale, quat, opacity, labels = _cloud_to_tensors(cloud, dev)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xyz, rgb, scale, quat)
            loss = criterion(logits, labels, opacity=opacity)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.item())

        model.eval()
        all_preds, all_tgts = [], []
        with torch.no_grad():
            for cloud in val_vox:
                xyz, rgb, scale, quat, _, labels = _cloud_to_tensors(cloud, dev)
                logits = model(xyz, rgb, scale, quat)
                all_preds.append(logits.argmax(dim=-1).cpu())
                all_tgts.append(labels.cpu())

        metrics = compute_segmentation_metrics(
            torch.cat(all_preds), torch.cat(all_tgts), num_classes=num_classes
        )
        history.append(
            {
                "epoch": epoch,
                "loss": epoch_loss / max(1, len(train_vox)),
                "val_miou": metrics.miou,
                "val_macc": metrics.macc,
            }
        )
        if metrics.miou >= best_miou:
            best_miou = metrics.miou
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_metrics is not None
    return {
        "variant": variant.upper(),
        "params": model.count_parameters(),
        "best_miou": best_metrics.miou,
        "best_macc": best_metrics.macc,
        "iou_per_class": best_metrics.iou_per_class.tolist(),
        "acc_per_class": best_metrics.acc_per_class.tolist(),
        "precision_per_class": best_metrics.precision_per_class.tolist(),
        "derived_precision_per_class": best_metrics.derived_precision_per_class.tolist(),
        "history": history,
        "best_state": best_state,
    }


def _make_synthetic_smoke_cloud(seed: int = 42, n_pts: int = 1200) -> GaussianCloud:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 6, size=n_pts, dtype=np.int64)
    xyz = rng.uniform([-10.0, -5.0, 0.0], [10.0, 5.0, 3.5], size=(n_pts, 3)).astype(np.float32)
    # Give classes distinct height/color priors so smoke test learns meaningful boundaries
    z_offsets = np.array([2.8, 0.05, 0.8, 3.1, 1.7, 3.15], dtype=np.float32)
    xyz[:, 2] = z_offsets[labels] + rng.normal(0.0, 0.12, size=n_pts).astype(np.float32)
    rgb = np.zeros((n_pts, 3), dtype=np.float32)
    palette = np.array(
        [
            [0.65, 0.30, 0.20],
            [0.25, 0.50, 0.50],
            [0.70, 0.85, 0.70],
            [0.10, 0.45, 0.35],
            [0.35, 0.65, 0.55],
            [0.85, 0.70, 0.30],
        ],
        dtype=np.float32,
    )
    rgb = np.clip(palette[labels] + rng.normal(0.0, 0.05, size=(n_pts, 3)).astype(np.float32), 0.0, 1.0)
    scale = rng.uniform(0.02, 0.15, size=(n_pts, 3)).astype(np.float32)
    scale[labels == 3, 2] = 0.005  # flat beam splats
    quat = rng.normal(size=(n_pts, 4)).astype(np.float32)
    opacity = np.where(labels == 0, rng.uniform(0.05, 0.95, size=n_pts), rng.uniform(0.85, 0.99, size=n_pts)).astype(np.float32)
    from src.reconstruction.colmap_3dgs_pipeline import rgb_to_sh_dc

    return GaussianCloud(
        xyz=xyz,
        scale=scale,
        quat=quat,
        opacity=opacity,
        sh_dc=rgb_to_sh_dc(rgb),
        rgb=rgb,
        labels=labels,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="GS-PTv3 / PTv3 6-Class Segmentation CLI")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--variant", choices=["M0", "M1", "M2", "M3"], default="M3")
    parser.add_argument("--preset", choices=["lite", "paper"], default="lite")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--synthetic-smoke", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seg = cfg["segmentation"]
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)

    if args.synthetic_smoke:
        cloud = _make_synthetic_smoke_cloud()
        tr, va = split_within_space_midline(cloud)
        res = train_segmentation_variant(
            [tr],
            [va],
            variant=args.variant,
            preset=args.preset,
            epochs=args.epochs,
            lr=seg["lr"],
            weight_decay=seg["weight_decay"],
            warmup_ratio=seg["warmup_ratio"],
            voxel_size_m=seg["voxel_size_m"],
            max_crop_points=seg["max_crop_points"],
            cfg=cfg,
            device=dev,
        )
        print(
            f"[{res['variant']}] params={res['params']:,} | best mIoU={res['best_miou']*100:.2f}% | "
            f"mAcc={res['best_macc']*100:.2f}%"
        )
    else:
        print("Pass --synthetic-smoke for self-contained verification or supply PLY dataset paths.")


if __name__ == "__main__":
    main()
