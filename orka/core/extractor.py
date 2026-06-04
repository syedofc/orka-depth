"""
Feature extraction utilities for ORKA.

The public package is intentionally small: it focuses on probing
intermediate representations from frozen backbones and comparing which
feature depth works best for a downstream task.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

VALID_POOLING_MODES = {None, "avg", "max", "flatten"}


class FeatureExtractor(nn.Module):
    """
    Extract features from an intermediate layer of a model.

    Parameters
    ----------
    model:
        Pre-trained PyTorch model.
    layer_name:
        Dotted layer path such as ``layer3``, ``stages.2``, or ``blocks.11``.
    pooling:
        Post-processing applied to the captured activations.
        ``"avg"`` is the default because it works well for linear probes.
        Set to ``None`` to return raw activations.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_name: str,
        pooling: Optional[str] = "avg",
    ) -> None:
        super().__init__()
        if pooling not in VALID_POOLING_MODES:
            raise ValueError(
                f"Unsupported pooling mode {pooling!r}. "
                f"Expected one of {sorted(str(mode) for mode in VALID_POOLING_MODES)}."
            )

        self.model = model
        self.layer_name = layer_name
        self.pooling = pooling
        self.features: Optional[torch.Tensor] = None

        self._register_hook()

    def _register_hook(self) -> None:
        """Register a forward hook on the requested module."""

        def hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            self.features = output

        layer = self._get_layer_by_name(self.model, self.layer_name)
        if layer is None:
            raise ValueError(f"Layer {self.layer_name!r} not found in model")
        layer.register_forward_hook(hook)

    def _get_layer_by_name(
        self, model: nn.Module, layer_name: str
    ) -> Optional[nn.Module]:
        """Resolve a dotted module path, including numeric list indices."""
        current: object = model
        for part in layer_name.split("."):
            if part.isdigit():
                if isinstance(current, (nn.Sequential, nn.ModuleList)):
                    current = current[int(part)]
                    continue
                return None
            if hasattr(current, part):
                current = getattr(current, part)
                continue
            return None

        return current if isinstance(current, nn.Module) else None

    def _pool_features(self, features: torch.Tensor) -> torch.Tensor:
        """Convert captured activations into a probe-friendly tensor."""
        if self.pooling is None:
            return features

        if features.ndim == 4:
            if self.pooling == "avg":
                return features.mean(dim=(2, 3))
            if self.pooling == "max":
                return features.amax(dim=(2, 3))
            return features.flatten(1)

        if features.ndim == 3:
            if self.pooling == "avg":
                return features.mean(dim=1)
            if self.pooling == "max":
                return features.amax(dim=1)
            return features.flatten(1)

        if self.pooling == "flatten" and features.ndim > 2:
            return features.flatten(1)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the model and return features from the requested layer.
        """
        self.features = None
        _ = self.model(x)
        if self.features is None:
            raise RuntimeError(
                f"No features were captured for layer {self.layer_name!r}. "
                "Check that the layer exists and is executed during the forward pass."
            )
        return self._pool_features(self.features)


def get_available_layers(model: nn.Module, depth_type: str = "blocks") -> List[str]:
    """
    Return layer names that are typically useful for probing.
    """
    layers: List[str] = []

    if hasattr(model, "layer1"):
        layers = ["layer1", "layer2", "layer3", "layer4"]
    elif hasattr(model, "stages"):
        layers = [f"stages.{idx}" for idx in range(len(model.stages))]
    elif hasattr(model, "blocks"):
        layers = [f"blocks.{idx}" for idx in range(len(model.blocks))]
    elif hasattr(model, "features"):
        if depth_type == "blocks":
            for idx, module in enumerate(model.features):
                if isinstance(module, (nn.Conv2d, nn.Sequential, nn.ModuleList)):
                    layers.append(f"features.{idx}")
        else:
            layers = [f"features.{idx}" for idx in range(len(model.features))]

    return layers


def map_depth_to_layer(model: nn.Module, depth: int) -> str:
    """
    Map a coarse depth value in ``[0, 50]`` to a concrete layer name.
    """
    if hasattr(model, "layer1"):
        if depth <= 10:
            return "layer1"
        if depth <= 20:
            return "layer2"
        if depth <= 35:
            return "layer3"
        return "layer4"

    if hasattr(model, "stages"):
        num_stages = len(model.stages)
        stage_idx = min(max(int(depth / 50 * num_stages), 0), num_stages - 1)
        return f"stages.{stage_idx}"

    if hasattr(model, "blocks"):
        num_blocks = len(model.blocks)
        block_idx = min(max(int(depth / 50 * num_blocks), 0), num_blocks - 1)
        return f"blocks.{block_idx}"

    if hasattr(model, "features"):
        num_features = len(model.features)
        feature_idx = min(max(int(depth / 50 * num_features), 0), num_features - 1)
        return f"features.{feature_idx}"

    raise ValueError("Unsupported architecture for depth mapping")


def extract_features_batch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    layer_name: str,
    device: str = "cuda",
    max_batches: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Extract pooled features and labels from a dataloader.
    """
    model.eval()
    model.to(device)

    extractor = FeatureExtractor(model, layer_name, pooling="avg")
    extractor.to(device)

    all_features = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            images = images.to(device)
            features = extractor(images)
            all_features.append(features.cpu())
            all_labels.append(labels)

    if not all_features:
        raise ValueError(
            "No batches were processed. Check dataloader contents and max_batches."
        )

    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)
