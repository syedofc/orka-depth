"""
Backward-compatible re-exports for feature extraction helpers.
"""

from .core.extractor import (
    FeatureExtractor,
    extract_features_batch,
    get_available_layers,
    map_depth_to_layer,
)

__all__ = [
    "FeatureExtractor",
    "extract_features_batch",
    "get_available_layers",
    "map_depth_to_layer",
]
