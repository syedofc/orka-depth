# Quickstart

This guide shows the intended workflow for the public ORKA package.

## 0. Install And Validate

Install directly from GitHub:

```bash
pip install "git+https://github.com/syedofc/orka-depth.git"
orka-validate
```

If you prefer a local clone:

```bash
git clone https://github.com/syedofc/orka-depth.git
cd orka-depth
pip install -e .
orka-validate
```

## 1. Load A Backbone And Inspect Layers

```python
import torch

from orka import get_available_layers
from orka.models import create_torchvision_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = create_torchvision_model("resnet18", pretrained=False).to(device)
model.eval()

print(get_available_layers(model))
```

This gives you a quick sanity check on what ORKA can probe for a given model.

## 2. Prepare A Probe Dataloader

ORKA expects a dataloader that returns `(images, labels)`.

```python
from torch.utils.data import DataLoader, TensorDataset

images = torch.randn(128, 3, 224, 224)
labels = torch.randint(0, 10, (128,))
loader = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=False)
```

For `pose` and `detection`, labels should be regression-style tensors in this
public release.

## 3. Pick Candidate Depths

You can choose a small manual sweep:

```python
depths = [10, 20, 30, 40, 50]
```

Or start from the built-in suggestion:

```python
from orka import suggest_depths_for_task

depths = suggest_depths_for_task("classification")
```

In practice, 4 to 7 candidate depths is a good starting point.

## 4. Run The Probe Sweep

```python
from orka import find_optimal_depth

result = find_optimal_depth(
    model=model,
    val_loader=loader,
    task_type="classification",
    depths=depths,
    device=device,
    num_epochs=3,
    max_val_batches=4,
)

print(result.best_depth)
print(result.best_layer)
print(result.all_scores)
```

Use `max_val_batches` when you want a fast first pass before scaling up.

## 5. Reuse The Best Layer

```python
from orka import FeatureExtractor

extractor = FeatureExtractor(model, result.best_layer)
features = extractor(images[:8].to(device))
print(features.shape)
```

By default, ORKA returns pooled features with shape `[batch, channels]`.

If you need raw activations instead:

```python
raw_extractor = FeatureExtractor(model, result.best_layer, pooling=None)
raw_features = raw_extractor(images[:8].to(device))
```

## 6. Move Into Your Real Pipeline

A practical ORKA workflow usually looks like this:

1. run a small sweep on frozen features
2. identify promising depths
3. reuse the best layer in your own trainer, metric loop, or downstream model
4. run your benchmark-faithful evaluation outside ORKA

That last step matters. ORKA is strongest as a selection tool, not a replacement
for your full task pipeline.

## 7. Try The CLI

```bash
orka-validate
orka-find --model resnet18 --task classification
```

The CLI is mainly for install validation and quick smoke tests.

## Practical Advice

- Start small, then widen the sweep only if the early signal looks promising.
- Keep `torch` and `torchvision` version-matched.
- Use `pooling=None` only when your downstream head really needs raw activations.
- Keep benchmark-specific metrics outside ORKA for cleaner control.
