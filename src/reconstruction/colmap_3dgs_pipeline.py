"""Stage 1: 4K->2K @ 0.5 Hz Keyframe Sampling, COLMAP SfM & 3DGS Pipeline, and PLY I/O.

Implements Eqs. (1)-(2) and Section 3.2 / 4.2 of:
"Monocular vision for autonomous inspection of underground infrastructure:
Coupling 3D Gaussian splatting and latent diffusion" (Automation in Construction).
"""

from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src import load_config

SH_C0 = 0.28209479177387814


def sh_dc_to_rgb(sh_dc: np.ndarray) -> np.ndarray:
    """Convert degree-0 spherical harmonics DC coefficients to [0, 1] RGB."""
    return np.clip(0.5 + SH_C0 * sh_dc, 0.0, 1.0).astype(np.float32)


def rgb_to_sh_dc(rgb: np.ndarray) -> np.ndarray:
    """Convert [0, 1] RGB colors to degree-0 spherical harmonics DC coefficients."""
    return ((np.clip(rgb, 0.0, 1.0) - 0.5) / SH_C0).astype(np.float32)


def quaternion_to_rotation_matrix_np(quat: np.ndarray) -> np.ndarray:
    """Convert (..., 4) (w, x, y, z) quaternions to (..., 3, 3) SO(3) matrices."""
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    r[..., 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    r[..., 0, 1] = 2.0 * (x * y - w * z)
    r[..., 0, 2] = 2.0 * (x * z + w * y)
    r[..., 1, 0] = 2.0 * (x * y + w * z)
    r[..., 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    r[..., 1, 2] = 2.0 * (y * z - w * x)
    r[..., 2, 0] = 2.0 * (x * z - w * y)
    r[..., 2, 1] = 2.0 * (y * z + w * x)
    r[..., 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return r


@dataclass
class GaussianCloud:
    """Explicit 3D Gaussian Splatting primitive container.

    Attributes:
        xyz: Centers mu_i in R^{N x 3}.
        scale: Strictly positive scales s_i in R_+^{N x 3}.
        quat: Rotation quaternions q_i = (w, x, y, z) in R^{N x 4}.
        opacity: Surface confidence opacity alpha_i in [0, 1]^N.
        sh_dc: Degree-0 spherical harmonic RGB coefficients in R^{N x 3}.
        rgb: Derived or stored [0, 1] RGB colors in R^{N x 3}.
        labels: Optional 6-class semantic labels in {0..5}^N.
    """

    xyz: np.ndarray
    scale: np.ndarray
    quat: np.ndarray
    opacity: np.ndarray
    sh_dc: np.ndarray
    rgb: np.ndarray | None = None
    labels: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.scale = np.asarray(self.scale, dtype=np.float32)
        self.quat = np.asarray(self.quat, dtype=np.float32)
        self.opacity = np.asarray(self.opacity, dtype=np.float32).reshape(-1)
        self.sh_dc = np.asarray(self.sh_dc, dtype=np.float32)
        if self.rgb is None:
            self.rgb = sh_dc_to_rgb(self.sh_dc)
        else:
            self.rgb = np.asarray(self.rgb, dtype=np.float32)
        if self.labels is not None:
            self.labels = np.asarray(self.labels, dtype=np.int64).reshape(-1)

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    def subset(self, indices: np.ndarray) -> "GaussianCloud":
        """Return a new GaussianCloud indexed by `indices`."""
        return GaussianCloud(
            xyz=self.xyz[indices],
            scale=self.scale[indices],
            quat=self.quat[indices],
            opacity=self.opacity[indices],
            sh_dc=self.sh_dc[indices],
            rgb=self.rgb[indices] if self.rgb is not None else None,
            labels=self.labels[indices] if self.labels is not None else None,
        )


def compute_keyframe_indices(
    num_frames: int,
    source_fps: float = 60.0,
    target_hz: float = 0.5,
) -> list[int]:
    """Compute uniform temporal sampling indices (default: 60 fps -> 0.5 Hz = every 120 frames)."""
    if num_frames <= 0:
        return []
    if source_fps <= 0 or target_hz <= 0:
        raise ValueError("source_fps and target_hz must be strictly positive.")
    stride = max(1, int(round(source_fps / target_hz)))
    return list(range(0, num_frames, stride))


def sample_and_resize_keyframes(
    frames_or_dir: str | Path | Sequence[np.ndarray | Image.Image],
    output_dir: str | Path | None = None,
    source_fps: float = 60.0,
    target_hz: float = 0.5,
    target_size: tuple[int, int] = (2048, 1080),
) -> list[np.ndarray]:
    """Sample keyframes at `target_hz` and resize from 4K to 2K resolution."""
    if isinstance(frames_or_dir, (str, Path)):
        src_dir = Path(frames_or_dir)
        files = sorted(
            [p for p in src_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}]
        )
        indices = compute_keyframe_indices(len(files), source_fps=source_fps, target_hz=target_hz)
        selected_items: list[Path | np.ndarray | Image.Image] = [files[i] for i in indices]
    else:
        indices = compute_keyframe_indices(len(frames_or_dir), source_fps=source_fps, target_hz=target_hz)
        selected_items = [frames_or_dir[i] for i in indices]

    resample = getattr(Image, "Resampling", Image).LANCZOS
    out_frames: list[np.ndarray] = []
    out_path = Path(output_dir) if output_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(selected_items):
        if isinstance(item, Path):
            img = Image.open(item).convert("RGB")
        elif isinstance(item, Image.Image):
            img = item.convert("RGB")
        else:
            arr = np.asarray(item)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr).convert("RGB")

        if img.size != target_size:
            img = img.resize(target_size, resample=resample)

        arr_out = np.asarray(img, dtype=np.uint8)
        out_frames.append(arr_out)
        if out_path is not None:
            img.save(out_path / f"frame_{idx:05d}.png")

    return out_frames


def build_colmap_sfm_commands(
    image_dir: str | Path,
    workspace_dir: str | Path,
    camera_model: str = "OPENCV",
    matcher: str = "sequential",
    colmap_bin: str = "colmap",
) -> list[list[str]]:
    """Construct reproducible COLMAP incremental SfM commands (Section 3.2)."""
    image_dir = str(image_dir)
    ws = Path(workspace_dir)
    db_path = str(ws / "database.db")
    sparse_dir = str(ws / "sparse")
    sparse_txt_dir = str(ws / "sparse_txt")

    matcher_cmd = "sequential_matcher" if matcher == "sequential" else "exhaustive_matcher"
    return [
        [
            colmap_bin,
            "feature_extractor",
            "--database_path",
            db_path,
            "--image_path",
            image_dir,
            "--ImageReader.camera_model",
            camera_model,
            "--ImageReader.single_camera",
            "1",
        ],
        [
            colmap_bin,
            matcher_cmd,
            "--database_path",
            db_path,
        ],
        [
            colmap_bin,
            "mapper",
            "--database_path",
            db_path,
            "--image_path",
            image_dir,
            "--output_path",
            sparse_dir,
        ],
        [
            colmap_bin,
            "model_converter",
            "--input_path",
            str(Path(sparse_dir) / "0"),
            "--output_path",
            sparse_txt_dir,
            "--output_type",
            "TXT",
        ],
    ]


def build_3dgs_train_command(
    colmap_workspace: str | Path,
    output_dir: str | Path,
    gs_repo_train_script: str | Path = "third_party/gaussian-splatting/train.py",
    iterations: int = 30000,
    lambda_dssim: float = 0.2,
    python_bin: str = "python",
) -> list[str]:
    """Construct canonical 3DGS optimization command matching Bucket B config."""
    return [
        python_bin,
        str(gs_repo_train_script),
        "-s",
        str(colmap_workspace),
        "-m",
        str(output_dir),
        "--iterations",
        str(iterations),
        "--lambda_dssim",
        str(lambda_dssim),
    ]


def run_command_sequence(commands: Iterable[Sequence[str]], dry_run: bool = True) -> list[str]:
    """Optionally execute external CLI commands; returns formatted command strings."""
    formatted = [" ".join(cmd) for cmd in commands]
    if dry_run:
        return formatted
    for cmd in commands:
        if shutil.which(cmd[0]) is None:
            raise FileNotFoundError(f"Executable '{cmd[0]}' not found in PATH.")
        subprocess.run(list(cmd), check=True)
    return formatted


def evaluate_gaussian_density_eq1(
    query_x: torch.Tensor,
    mu: torch.Tensor,
    scale: torch.Tensor,
    quat: torch.Tensor,
    alpha: torch.Tensor,
    ridge_eps: float = 1e-6,
) -> torch.Tensor:
    """Evaluate explicit 3D Gaussian primitive density G(x) via Eq. (1).

    G(x) = alpha * exp(-0.5 * (x - mu)^T Sigma^{-1} (x - mu)),
    where Sigma = R S S^T R^T.

    Args:
        query_x: Query points of shape (M, 3) or (N, M, 3).
        mu: Centers of shape (N, 3).
        scale: Positive scales of shape (N, 3).
        quat: Rotation quaternions (w, x, y, z) of shape (N, 4).
        alpha: Opacity values in [0, 1] of shape (N,).
        ridge_eps: Small positive ridge for strict positive-definite inversion.

    Returns:
        Density tensor of shape (N, M) evaluated across all primitives and queries.
    """
    q = quat / (torch.linalg.norm(quat, dim=-1, keepdim=True) + 1e-12)
    w, x, y, z = q.unbind(dim=-1)
    r = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).view(-1, 3, 3)

    s_pos = scale.clamp_min(1e-6)
    rs = r * s_pos.unsqueeze(1)  # R * diag(s)
    sigma = torch.bmm(rs, rs.transpose(1, 2))
    eye = torch.eye(3, device=sigma.device, dtype=sigma.dtype).unsqueeze(0)
    sigma_inv = torch.linalg.inv(sigma + ridge_eps * eye)

    if query_x.dim() == 2:
        diff = query_x.unsqueeze(0) - mu.unsqueeze(1)  # (N, M, 3)
    else:
        diff = query_x - mu.unsqueeze(1)
    quad = torch.einsum("nmi,nij,nmj->nm", diff, sigma_inv, diff)
    return alpha.unsqueeze(-1) * torch.exp(-0.5 * quad)


def _gaussian_window_2d(window_size: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


def compute_3dgs_loss_eq2(
    pred_img: torch.Tensor,
    target_img: torch.Tensor,
    lambda_dssim: float = 0.2,
    window_size: int = 11,
) -> torch.Tensor:
    """Compute photometric 3DGS optimization objective Eq. (2):
    L_3DGS = (1 - lambda) * L1 + lambda * (1 - SSIM).

    Args:
        pred_img: Predicted image tensor (B, C, H, W) in [0, 1].
        target_img: Ground truth image tensor (B, C, H, W) in [0, 1].
        lambda_dssim: Weight balancing L1 and D-SSIM (default 0.2).
        window_size: Gaussian window size for SSIM.
    """
    l1_loss = F.l1_loss(pred_img, target_img)
    channels = pred_img.shape[1]
    pad = window_size // 2
    window = _gaussian_window_2d(window_size, channels, pred_img.device, pred_img.dtype)

    mu1 = F.conv2d(pred_img, window, padding=pad, groups=channels)
    mu2 = F.conv2d(target_img, window, padding=pad, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred_img * pred_img, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target_img * target_img, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred_img * target_img, window, padding=pad, groups=channels) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    dssim_loss = (1.0 - ssim_map).mean()
    return (1.0 - lambda_dssim) * l1_loss + lambda_dssim * dssim_loss


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x_clip))).astype(np.float32)


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip)).astype(np.float32)


_PLY_TYPE_MAP = {
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "char": ("b", 1),
    "int8": ("b", 1),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "short": ("h", 2),
    "int16": ("h", 2),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "int": ("i", 4),
    "int32": ("i", 4),
}


def write_gaussian_ply(
    path: str | Path,
    cloud: GaussianCloud,
    store_activated: bool = False,
) -> Path:
    """Write a 3DGS GaussianCloud to binary little-endian PLY format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(cloud)

    scales_out = cloud.scale if store_activated else np.log(np.clip(cloud.scale, 1e-8, None))
    opacity_out = cloud.opacity if store_activated else _logit(cloud.opacity)

    fields: list[tuple[str, str, np.ndarray]] = [
        ("x", "float", cloud.xyz[:, 0].astype(np.float32)),
        ("y", "float", cloud.xyz[:, 1].astype(np.float32)),
        ("z", "float", cloud.xyz[:, 2].astype(np.float32)),
        ("scale_0", "float", scales_out[:, 0].astype(np.float32)),
        ("scale_1", "float", scales_out[:, 1].astype(np.float32)),
        ("scale_2", "float", scales_out[:, 2].astype(np.float32)),
        ("rot_0", "float", cloud.quat[:, 0].astype(np.float32)),
        ("rot_1", "float", cloud.quat[:, 1].astype(np.float32)),
        ("rot_2", "float", cloud.quat[:, 2].astype(np.float32)),
        ("rot_3", "float", cloud.quat[:, 3].astype(np.float32)),
        ("opacity", "float", opacity_out.astype(np.float32)),
        ("f_dc_0", "float", cloud.sh_dc[:, 0].astype(np.float32)),
        ("f_dc_1", "float", cloud.sh_dc[:, 1].astype(np.float32)),
        ("f_dc_2", "float", cloud.sh_dc[:, 2].astype(np.float32)),
    ]
    if cloud.labels is not None:
        fields.append(("label", "int", cloud.labels.astype(np.int32)))

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ]
    dtype_desc = []
    for name, ply_t, _ in fields:
        header_lines.append(f"property {ply_t} {name}")
        dtype_desc.append((name, "<" + _PLY_TYPE_MAP[ply_t][0]))
    header_lines.append("end_header\n")

    structured = np.empty(n, dtype=dtype_desc)
    for name, _, arr in fields:
        structured[name] = arr

    with open(out_path, "wb") as f:
        f.write("\n".join(header_lines).encode("ascii"))
        structured.tofile(f)
    return out_path


def read_gaussian_ply(
    path: str | Path,
    already_activated: bool = False,
) -> GaussianCloud:
    """Load 3DGS primitives (mu, scale, quat, opacity, sh_dc, optional label) from PLY."""
    ply_path = Path(path)
    with open(ply_path, "rb") as f:
        fmt = None
        num_vertices = 0
        properties: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            line_bytes = f.readline()
            if not line_bytes:
                raise ValueError(f"Malformed PLY header in {ply_path}")
            line = line_bytes.decode("ascii").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    num_vertices = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                properties.append((parts[1], parts[2]))
            elif line == "end_header":
                break

        if fmt == "binary_little_endian":
            dtype_desc = [(name, "<" + _PLY_TYPE_MAP[ptype][0]) for ptype, name in properties]
            data = np.fromfile(f, dtype=dtype_desc, count=num_vertices)
            cols = {name: data[name] for _, name in properties}
        elif fmt == "ascii":
            rows = []
            for _ in range(num_vertices):
                rows.append([float(v) for v in f.readline().decode("ascii").split()])
            arr = np.asarray(rows, dtype=np.float64)
            cols = {name: arr[:, idx] for idx, (_, name) in enumerate(properties)}
        else:
            raise ValueError(f"Unsupported PLY format '{fmt}' in {ply_path}")

    xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=-1).astype(np.float32)

    if {"scale_0", "scale_1", "scale_2"}.issubset(cols):
        raw_scale = np.stack([cols["scale_0"], cols["scale_1"], cols["scale_2"]], axis=-1)
        scale = (
            np.clip(raw_scale, 1e-8, None).astype(np.float32)
            if already_activated
            else np.exp(np.clip(raw_scale, -20.0, 20.0)).astype(np.float32)
        )
    else:
        scale = np.full((num_vertices, 3), 0.05, dtype=np.float32)

    if {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(cols):
        quat = np.stack([cols["rot_0"], cols["rot_1"], cols["rot_2"], cols["rot_3"]], axis=-1).astype(np.float32)
    else:
        quat = np.zeros((num_vertices, 4), dtype=np.float32)
        quat[:, 0] = 1.0

    if "opacity" in cols:
        raw_op = np.asarray(cols["opacity"], dtype=np.float32)
        opacity = np.clip(raw_op, 0.0, 1.0) if already_activated else _sigmoid(raw_op)
    else:
        opacity = np.ones(num_vertices, dtype=np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"}.issubset(cols):
        sh_dc = np.stack([cols["f_dc_0"], cols["f_dc_1"], cols["f_dc_2"]], axis=-1).astype(np.float32)
        rgb = sh_dc_to_rgb(sh_dc)
    elif {"red", "green", "blue"}.issubset(cols):
        rgb_raw = np.stack([cols["red"], cols["green"], cols["blue"]], axis=-1).astype(np.float32)
        rgb = rgb_raw / 255.0 if rgb_raw.max() > 1.0 else rgb_raw
        sh_dc = rgb_to_sh_dc(rgb)
    else:
        rgb = np.full((num_vertices, 3), 0.5, dtype=np.float32)
        sh_dc = rgb_to_sh_dc(rgb)

    labels = None
    for lbl_key in ("label", "semantic_label", "scalar_label"):
        if lbl_key in cols:
            labels = np.asarray(cols[lbl_key], dtype=np.int64)
            break

    return GaussianCloud(
        xyz=xyz,
        scale=scale,
        quat=quat,
        opacity=opacity,
        sh_dc=sh_dc,
        rgb=rgb,
        labels=labels,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="COLMAP SfM & 3DGS Reconstruction CLI")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--mode", choices=["print-commands", "inspect-ply"], default="print-commands")
    parser.add_argument("--image-dir", type=str, default="data/Space4/rgb_2k_0.5hz")
    parser.add_argument("--workspace-dir", type=str, default="outputs/Space4_colmap")
    parser.add_argument("--ply", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    rec = cfg["reconstruction"]

    if args.mode == "print-commands":
        sfm_cmds = build_colmap_sfm_commands(args.image_dir, args.workspace_dir)
        gs_cmd = build_3dgs_train_command(
            args.workspace_dir,
            Path(args.workspace_dir) / "3dgs_out",
            iterations=rec["gs_iterations"],
            lambda_dssim=rec["gs_lambda_dssim"],
        )
        for line in run_command_sequence([*sfm_cmds, gs_cmd], dry_run=True):
            print(line)
    elif args.mode == "inspect-ply":
        if not args.ply:
            raise ValueError("--ply is required for inspect-ply mode")
        cloud = read_gaussian_ply(args.ply)
        print(
            f"Loaded {len(cloud)} Gaussians | opacity mean={cloud.opacity.mean():.3f} | "
            f"scale median={np.median(cloud.scale):.4f} m | labels={'yes' if cloud.labels is not None else 'no'}"
        )


if __name__ == "__main__":
    main()
