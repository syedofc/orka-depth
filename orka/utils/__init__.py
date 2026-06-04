"""
Small utility helpers for the ORKA public package.
"""

from __future__ import annotations

from typing import Iterable, List

import torch


def parse_depths(raw_value: str) -> List[int]:
    """Parse a comma-separated depth list such as ``'10,20,27,35,50'``."""
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError("No depth values were provided.")
    return [int(value) for value in values]


def choose_device(preferred: str = "auto") -> str:
    """Resolve a user-friendly device string."""
    if preferred == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if preferred == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return preferred


def format_scores(scores: Iterable[tuple[int, float]]) -> str:
    """Render probe scores for terminal output."""
    lines = []
    for depth, score in scores:
        lines.append(f"depth={depth:<3} score={score:.4f}")
    return "\n".join(lines)


__all__ = ["choose_device", "format_scores", "parse_depths"]
