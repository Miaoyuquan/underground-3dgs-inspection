"""2D orthographic projection and generative topology completion (Pix2Pix & Conditional LDM)."""

from .orthographic_projection import (
    DEFAULT_PALETTE_RGB,
    augment_floorplan_pair,
    decode_rgb_to_classes,
    encode_classes_to_rgb,
    project_3d_semantics_to_2d,
)
from .pix2pix import (
    PatchGANDiscriminator,
    Pix2PixModel,
    Pix2PixUNetGenerator,
)
from .conditional_ldm import (
    ConditionalDiffusionUNet,
    ConditionalLDM,
    StructuralMapVAE,
)
from .train_completion import (
    CompletionMetrics,
    compute_completion_metrics,
    evaluate_8cell_macro_mean,
    train_completion_model,
)

__all__ = [
    "DEFAULT_PALETTE_RGB",
    "augment_floorplan_pair",
    "decode_rgb_to_classes",
    "encode_classes_to_rgb",
    "project_3d_semantics_to_2d",
    "PatchGANDiscriminator",
    "Pix2PixModel",
    "Pix2PixUNetGenerator",
    "ConditionalDiffusionUNet",
    "ConditionalLDM",
    "StructuralMapVAE",
    "CompletionMetrics",
    "compute_completion_metrics",
    "evaluate_8cell_macro_mean",
    "train_completion_model",
]
