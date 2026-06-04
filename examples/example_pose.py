"""
Example: probing intermediate depth for a pose-style regression task.

This example uses synthetic data so it can run anywhere. Replace the dataset
with your own keypoint targets for a real project.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from orka import FeatureExtractor, find_optimal_depth
from orka.models import create_torchvision_model


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_torchvision_model("resnet50", pretrained=False).to(device)
    model.eval()

    num_samples = 128
    images = torch.randn(num_samples, 3, 224, 224)
    keypoints = torch.randn(num_samples, 17 * 2)
    loader = DataLoader(TensorDataset(images, keypoints), batch_size=16, shuffle=False)

    result = find_optimal_depth(
        model=model,
        val_loader=loader,
        task_type="pose",
        depths=[15, 20, 25, 27, 30, 35, 40],
        device=device,
        num_epochs=3,
        verbose=True,
    )

    print("\nBest depth:", result.best_depth)
    print("Best layer:", result.best_layer)

    extractor = FeatureExtractor(model, result.best_layer).to(device)
    sample_images = images[:8].to(device)
    with torch.no_grad():
        features = extractor(sample_images)

    head = nn.Sequential(
        nn.Linear(features.shape[1], 256),
        nn.ReLU(),
        nn.Linear(256, 17 * 2),
    ).to(device)
    print("Feature shape:", tuple(features.shape))
    print("Task head output shape:", tuple(head(features).shape))


if __name__ == "__main__":
    main()
