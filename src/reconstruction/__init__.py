"""3D reconstruction (COLMAP SfM + 3DGS) and TLS C2C metrology utilities."""

from .colmap_3dgs_pipeline import (
    SH_C0,
    GaussianCloud,
    build_3dgs_train_command,
    build_colmap_sfm_commands,
    compute_3dgs_loss_eq2,
    compute_keyframe_indices,
    evaluate_gaussian_density_eq1,
    quaternion_to_rotation_matrix_np,
    read_gaussian_ply,
    sample_and_resize_keyframes,
    sh_dc_to_rgb,
    rgb_to_sh_dc,
    write_gaussian_ply,
)
from .c2c_evaluator import (
    AlignmentResult,
    C2CMetrics,
    compute_c2c_metrics,
    icp_align,
    umeyama_alignment,
)

__all__ = [
    "SH_C0",
    "GaussianCloud",
    "build_3dgs_train_command",
    "build_colmap_sfm_commands",
    "compute_3dgs_loss_eq2",
    "compute_keyframe_indices",
    "evaluate_gaussian_density_eq1",
    "quaternion_to_rotation_matrix_np",
    "read_gaussian_ply",
    "sample_and_resize_keyframes",
    "sh_dc_to_rgb",
    "rgb_to_sh_dc",
    "write_gaussian_ply",
    "AlignmentResult",
    "C2CMetrics",
    "compute_c2c_metrics",
    "icp_align",
    "umeyama_alignment",
]
