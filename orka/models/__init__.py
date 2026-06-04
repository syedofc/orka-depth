"""
Small model-loading helpers used by ORKA examples and CLI tools.
"""

from __future__ import annotations

import inspect
from typing import Callable

import torchvision.models as tv_models


def create_torchvision_model(model_name: str, pretrained: bool = True):
    """
    Create a torchvision model by name.

    This helper keeps the public examples compact and provides a single place
    to handle newer ``weights=...`` APIs when available.
    """
    if not hasattr(tv_models, model_name):
        raise ValueError(f"Unknown torchvision model: {model_name}")

    builder: Callable = getattr(tv_models, model_name)
    parameters = inspect.signature(builder).parameters

    if not pretrained:
        return (
            builder(weights=None)
            if "weights" in parameters
            else builder(pretrained=False)
        )

    if "weights" in parameters:
        try:
            weights_enum = tv_models.get_model_weights(builder)
            return builder(weights=weights_enum.DEFAULT)
        except Exception:
            try:
                return builder(weights="DEFAULT")
            except Exception:
                return builder(pretrained=True)
    return builder(pretrained=True)


__all__ = ["create_torchvision_model"]
