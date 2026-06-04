"""
Backward-compatible re-exports for search helpers.
"""

from .core.search import DepthSearchResult, find_optimal_depth, suggest_depths_for_task

__all__ = [
    "DepthSearchResult",
    "find_optimal_depth",
    "suggest_depths_for_task",
]
