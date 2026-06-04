"""
Example: probing intermediate depth for image classification.

This is a synthetic smoke test meant to show the public API. Replace the
dataset with your own classification loader for a real task.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from orka import find_optimal_depth
from orka.models import create_torchvision_model


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = create_torchvision_model("resnet18", pretrained=False).to(device)
    model.eval()

    num_samples = 160
    images = torch.randn(num_samples, 3, 224, 224)
    labels = torch.randint(0, 10, (num_samples,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=False)

    result = find_optimal_depth(
        model=model,
        val_loader=loader,
        task_type="classification",
        depths=[10, 20, 30, 40, 50],
        device=device,
        num_epochs=3,
        verbose=True,
    )

    print("\nBest depth:", result.best_depth)
    print("All scores:")
    for depth, score in sorted(result.all_scores.items()):
        print(f"  depth={depth:<3} score={score:.4f}")


if __name__ == "__main__":
    main()
