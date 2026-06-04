# Quickstart

This guide shows the intended workflow for the public ORKA package.

## 1. Load A Backbone

```python
import torch
from orka.models import create_torchvision_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = create_torchvision_model("resnet18", pretrained=False).to(device)
model.eval()
```

## 2. Prepare A Probe Dataloader

ORKA expects a dataloader that returns `(images, labels)`.

```python
from torch.utils.data import DataLoader, TensorDataset

images = torch.randn(128, 3, 224, 224)
labels = torch.randint(0, 10, (128,))
loader = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=False)
```

For `pose` and `detection`, labels should be regression-style tensors in this public release.

## 3. Search Candidate Depths

```python
from orka import find_optimal_depth

result = find_optimal_depth(
    model=model,
    val_loader=loader,
    task_type="classification",
    depths=[10, 20, 30, 40, 50],
    device=device,
    num_epochs=3,
)

print(result.best_depth)
print(result.best_layer)
print(result.all_scores)
```

## 4. Reuse The Best Layer

```python
from orka import FeatureExtractor

extractor = FeatureExtractor(model, result.best_layer)
features = extractor(images[:8].to(device))
print(features.shape)
```

By default, features are pooled to shape `[batch, channels]`. If you need raw activations:

```python
raw_extractor = FeatureExtractor(model, result.best_layer, pooling=None)
raw_features = raw_extractor(images[:8].to(device))
```

## 5. Try The CLI

```bash
orka-validate
orka-find --model resnet18 --task classification
```

## Practical Advice

- Start with 4 to 7 candidate depths, not dozens.
- Use a small probe subset first, then scale up.
- Keep your real task metric outside ORKA if you need benchmark-faithful evaluation.
- Treat ORKA as a fast selection tool, not a replacement for your full training pipeline.
