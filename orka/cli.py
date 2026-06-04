"""
Command-line entry points for the ORKA public package.
"""

from __future__ import annotations

import argparse
import platform
import sys

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, TensorDataset

from . import (
    __version__,
    find_optimal_depth,
    get_available_layers,
    suggest_depths_for_task,
)
from .models import create_torchvision_model
from .utils import choose_device, format_scores, parse_depths


def _build_demo_loader(task_type: str, num_samples: int, image_size: int) -> DataLoader:
    images = torch.randn(num_samples, 3, image_size, image_size)
    if task_type == "classification":
        labels = torch.randint(0, 10, (num_samples,))
    else:
        labels = torch.randn(num_samples, 34)
    dataset = TensorDataset(images, labels)
    return DataLoader(dataset, batch_size=min(16, num_samples), shuffle=False)


def _build_find_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a small ORKA probe on synthetic data."
    )
    parser.add_argument("--model", default="resnet18", help="torchvision model name")
    parser.add_argument(
        "--task",
        default="classification",
        choices=["classification", "detection", "pose", "custom"],
        help="Probe task type",
    )
    parser.add_argument("--depths", default="", help="Comma-separated depths to test")
    parser.add_argument(
        "--num-samples", type=int, default=64, help="Synthetic sample count"
    )
    parser.add_argument(
        "--image-size", type=int, default=224, help="Synthetic image size"
    )
    parser.add_argument(
        "--num-epochs", type=int, default=2, help="Probe head training epochs"
    )
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto")
    return parser


def find_optimal_depth_cli() -> None:
    """Entry point for ``orka-find``."""
    parser = _build_find_parser()
    args = parser.parse_args()

    device = choose_device(args.device)
    model = create_torchvision_model(args.model, pretrained=False)
    loader = _build_demo_loader(args.task, args.num_samples, args.image_size)
    depths = (
        parse_depths(args.depths) if args.depths else suggest_depths_for_task(args.task)
    )

    result = find_optimal_depth(
        model=model,
        val_loader=loader,
        task_type=args.task,
        depths=depths,
        device=device,
        num_epochs=args.num_epochs,
        verbose=False,
    )

    print(f"ORKA {__version__}")
    print(f"Model: {args.model}")
    print(f"Task: {args.task}")
    print(result)
    print(format_scores(sorted(result.all_scores.items())))


def validate_installation() -> None:
    """Entry point for ``orka-validate``."""
    model = create_torchvision_model("resnet18", pretrained=False)
    layers = get_available_layers(model)
    result = {
        "version": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "platform": platform.platform(),
        "sample_layers": layers[:4],
    }

    print("ORKA installation looks good:")
    for key, value in result.items():
        print(f"  {key}: {value}")


def main() -> None:
    """
    Allow ``python -m orka.cli`` for local smoke testing.
    """
    parser = argparse.ArgumentParser(description="ORKA command-line tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate", help="Run an installation smoke test")
    subparsers.add_parser("find", help="Run a synthetic depth probe")
    args, remaining = parser.parse_known_args()

    if args.command == "validate":
        validate_installation()
        return

    find_parser = _build_find_parser()
    find_args = find_parser.parse_args(remaining)
    device = choose_device(find_args.device)
    model = create_torchvision_model(find_args.model, pretrained=False)
    loader = _build_demo_loader(
        find_args.task, find_args.num_samples, find_args.image_size
    )
    depths = (
        parse_depths(find_args.depths)
        if find_args.depths
        else suggest_depths_for_task(find_args.task)
    )

    result = find_optimal_depth(
        model=model,
        val_loader=loader,
        task_type=find_args.task,
        depths=depths,
        device=device,
        num_epochs=find_args.num_epochs,
        verbose=False,
    )
    print(result)
    print(format_scores(sorted(result.all_scores.items())))


if __name__ == "__main__":
    main()
