"""
Core search algorithm for probing intermediate feature depth.

The public ORKA package uses lightweight probe heads so users can compare
candidate layers quickly before training a full downstream model.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .extractor import extract_features_batch, map_depth_to_layer

VALID_TASK_TYPES = {"classification", "detection", "pose", "custom"}


@dataclass
class DepthSearchResult:
    """
    Results from an ORKA depth probe.
    """

    best_depth: int
    best_layer: str
    best_score: float
    all_scores: Dict[int, float]
    search_time: float
    num_depths_tested: int

    def __str__(self) -> str:
        return (
            "ORKA Search Results:\n"
            f"  Best Depth: {self.best_depth}\n"
            f"  Best Layer: {self.best_layer}\n"
            f"  Best Score: {self.best_score:.4f}\n"
            f"  Depths Tested: {self.num_depths_tested}\n"
            f"  Search Time: {self.search_time:.1f}s"
        )


def find_optimal_depth(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    task_type: str = "classification",
    depths: Optional[List[int]] = None,
    device: str = "cuda",
    num_epochs: int = 10,
    lr: float = 0.001,
    verbose: bool = True,
    max_val_batches: Optional[int] = None,
) -> DepthSearchResult:
    """
    Probe several candidate depths and return the best-scoring one.

    Notes
    -----
    ``val_loader`` is treated as a probe dataset here. ORKA extracts features
    at each candidate depth, fits a lightweight head, and compares scores.
    """

    if task_type not in VALID_TASK_TYPES:
        raise ValueError(
            f"Unsupported task_type {task_type!r}. "
            f"Expected one of {sorted(VALID_TASK_TYPES)}."
        )
    if max_val_batches is not None and max_val_batches <= 0:
        raise ValueError("max_val_batches must be positive when provided.")

    if depths is None:
        depths = suggest_depths_for_task(task_type)
    if not depths:
        raise ValueError("depths must contain at least one candidate depth.")

    start_time = time.time()

    if verbose:
        print("ORKA: Searching for optimal depth...")
        print(f"  Testing {len(depths)} depths: {depths}")
        print(f"  Task type: {task_type}")
        print()

    all_scores: Dict[int, float] = {}
    best_depth: Optional[int] = None
    best_score = -float("inf")
    best_layer: Optional[str] = None

    iterator = tqdm(depths, desc="Testing depths") if verbose else depths
    for depth in iterator:
        try:
            layer_name = map_depth_to_layer(model, depth)
            if verbose:
                print(f"Testing depth {depth} (layer: {layer_name})...")

            features, labels = extract_features_batch(
                model=model,
                dataloader=val_loader,
                layer_name=layer_name,
                device=device,
                max_batches=max_val_batches,
            )

            score = _train_and_evaluate_head(
                features=features,
                labels=labels,
                task_type=task_type,
                num_epochs=num_epochs,
                lr=lr,
                device=device,
            )
            all_scores[depth] = score

            if score > best_score:
                best_score = score
                best_depth = depth
                best_layer = layer_name
        except Exception as exc:  # pragma: no cover - error path still reported
            if verbose:
                print(f"  Depth {depth} failed: {exc}")
            all_scores[depth] = 0.0

    if best_depth is None or best_layer is None:
        raise RuntimeError(
            "ORKA could not score any candidate depth. "
            "Check that the model, dataloader, and task labels are compatible."
        )

    return DepthSearchResult(
        best_depth=best_depth,
        best_layer=best_layer,
        best_score=best_score,
        all_scores=all_scores,
        search_time=time.time() - start_time,
        num_depths_tested=len(depths),
    )


def _train_and_evaluate_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    task_type: str,
    num_epochs: int,
    lr: float,
    device: str,
) -> float:
    """Fit a lightweight probe head and return a comparable score."""

    num_samples = features.shape[0]
    if num_samples < 2:
        raise ValueError("At least two samples are required to score a depth.")

    feature_dim = features.shape[1]

    if task_type == "classification":
        num_classes = int(labels.max().item()) + 1
        head = nn.Linear(feature_dim, num_classes)
        criterion: nn.Module = nn.CrossEntropyLoss()
    elif task_type in {"detection", "pose"}:
        output_dim = 1 if labels.ndim == 1 else labels.shape[1]
        head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )
        criterion = nn.MSELoss()
    else:
        num_classes = int(labels.max().item()) + 1
        head = nn.Linear(feature_dim, num_classes)
        criterion = nn.CrossEntropyLoss()

    head = head.to(device)
    features = features.to(device)
    labels = labels.to(device)

    split_idx = max(1, int(0.8 * num_samples))
    if split_idx >= num_samples:
        split_idx = num_samples - 1

    features_train = features[:split_idx]
    labels_train = labels[:split_idx]
    features_val = features[split_idx:]
    labels_val = labels[split_idx:]

    optimizer = optim.Adam(head.parameters(), lr=lr)

    head.train()
    for _epoch in range(num_epochs):
        batch_size = max(1, min(64, num_samples // 4 or 1))
        num_batches = (split_idx + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, split_idx)

            batch_features = features_train[start_idx:end_idx]
            batch_labels = labels_train[start_idx:end_idx]

            optimizer.zero_grad()
            outputs = head(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

    head.eval()
    with torch.no_grad():
        outputs = head(features_val)
        if task_type == "classification":
            predictions = outputs.argmax(dim=1)
            return (predictions == labels_val).float().mean().item()
        mse = criterion(outputs, labels_val).item()
        return -mse


def suggest_depths_for_task(task_type: str) -> List[int]:
    """
    Return a sensible default sweep for the requested task.
    """
    if task_type not in VALID_TASK_TYPES:
        raise ValueError(
            f"Unsupported task_type {task_type!r}. "
            f"Expected one of {sorted(VALID_TASK_TYPES)}."
        )
    if task_type == "classification":
        return [35, 40, 45, 50]
    if task_type == "detection":
        return [20, 25, 30, 35, 40, 45, 50]
    if task_type == "pose":
        return [15, 20, 25, 27, 30, 35, 40]
    return [10, 15, 20, 25, 30, 35, 40, 45, 50]
