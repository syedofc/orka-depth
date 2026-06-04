"""
ORKA: Optimal Representation from K-th Activation
Official PyTorch implementation

Main API exports
"""

from .core.search import find_optimal_depth, DepthSearchResult, suggest_depths_for_task
from .core.extractor import (
    FeatureExtractor,
    extract_features_batch,
    get_available_layers,
    map_depth_to_layer,
)
from .models import create_torchvision_model
from .version import __version__

__all__ = [
    "find_optimal_depth",
    "DepthSearchResult",
    "suggest_depths_for_task",
    "FeatureExtractor",
    "extract_features_batch",
    "get_available_layers",
    "map_depth_to_layer",
    "create_torchvision_model",
    "__version__",
]
