"""3D Gaussian-informed semantic segmentation (GS-PTv3, GM-PE, OWCL, Serialization)."""

from .gm_pe import (
    EuclideanRelativePE,
    GaussianManifoldPE,
    assemble_regularized_precision,
    compute_patch_mahalanobis,
    quaternion_to_rotation_matrix,
)
from .owcl_loss import (
    OpacityWeightedConfidenceLoss,
    compute_inverse_log_class_weights,
)
from .serialization import (
    hilbert3d_encode,
    morton3d_encode,
    serialize_points,
    spherical_crop_cloud,
    voxelize_gaussians,
)
from .gs_ptv3 import GSPTv3, build_gs_ptv3_variant
from .train_seg import (
    SegmentationMetrics,
    compute_derived_precision,
    compute_factorial_synergy,
    compute_segmentation_metrics,
    split_within_space_midline,
    train_segmentation_variant,
)

__all__ = [
    "EuclideanRelativePE",
    "GaussianManifoldPE",
    "assemble_regularized_precision",
    "compute_patch_mahalanobis",
    "quaternion_to_rotation_matrix",
    "OpacityWeightedConfidenceLoss",
    "compute_inverse_log_class_weights",
    "hilbert3d_encode",
    "morton3d_encode",
    "serialize_points",
    "spherical_crop_cloud",
    "voxelize_gaussians",
    "GSPTv3",
    "build_gs_ptv3_variant",
    "SegmentationMetrics",
    "compute_derived_precision",
    "compute_factorial_synergy",
    "compute_segmentation_metrics",
    "split_within_space_midline",
    "train_segmentation_variant",
]
