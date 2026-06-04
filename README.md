# ORKA

ORKA is a small PyTorch toolkit for **probing which intermediate layer of a frozen backbone works best for a downstream task**.

Instead of assuming that the final layer is always best, ORKA lets you:

- extract features from candidate depths
- train a lightweight probe head for each depth
- compare scores quickly
- reuse the best layer in your own training or inference pipeline

This public release is designed to be **usable and honest**. It packages the reusable library API, examples, tests, and docs. It does **not** claim to be the full experimental reproduction repository.

## Why It Has Potential

ORKA has the most potential as a **research utility and workflow accelerator**.

Good fits:

- fast feature-depth sweeps before expensive downstream training
- educational demos for representation analysis
- lightweight transfer-learning baselines for labs and students
- architecture comparison studies across frozen backbones
- internal model-inspection tooling inside larger vision projects

Less strong fits today:

- full benchmark-faithful evaluation for detection or pose
- production inference serving
- end-to-end task training frameworks

That positioning matters. As a clean probing toolkit, ORKA is useful and believable.

## What This Repo Includes

- A lightweight feature extractor for ResNet, ConvNeXt, MobileNet, and block-based models such as ViT-style backbones
- A depth-search routine for fast linear or regression-style probing
- Small CLI tools for installation validation and synthetic smoke tests
- Example scripts for classification and pose-style regression tasks
- Unit tests and basic packaging metadata

## Installation

```bash
pip install -e .
```

For development tools:

```bash
pip install -e ".[dev]"
```

Run a quick smoke test:

```bash
orka-validate
```

## Compatibility

Current package metadata:

- Python: `>=3.9`
- torch: `>=1.13.0`
- torchvision: `>=0.14.0`
- numpy: `>=1.21.0`
- tqdm: `>=4.64.0`

Recommended setup for the least friction:

- Python `3.10` or `3.11`
- a matching `torch` and `torchvision` pair installed from the official PyTorch selector

CI / intended support matrix:

- Python `3.9`, `3.10`, `3.11`, `3.12`

Important:

- Do not mix arbitrary `torch` and `torchvision` versions.
- Install them as a matched pair from PyTorch first, then install ORKA.
- Run `orka-validate` after install to confirm the exact versions on your machine.

## Quick Example

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from orka import FeatureExtractor, find_optimal_depth
from orka.models import create_torchvision_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = create_torchvision_model("resnet18", pretrained=False).to(device)

images = torch.randn(128, 3, 224, 224)
labels = torch.randint(0, 10, (128,))
loader = DataLoader(TensorDataset(images, labels), batch_size=16, shuffle=False)

result = find_optimal_depth(
    model=model,
    val_loader=loader,
    task_type="classification",
    depths=[10, 20, 30, 40, 50],
    device=device,
    num_epochs=3,
)

print(result.best_depth, result.best_layer)

extractor = FeatureExtractor(model, result.best_layer)
features = extractor(images[:8].to(device))
print(features.shape)
```

By default, `FeatureExtractor` returns pooled 2D features, which is convenient for probe heads. Set `pooling=None` if you want raw activations.

## Command Line

Validate installation:

```bash
orka-validate
```

Run a synthetic depth probe:

```bash
orka-find --model resnet18 --task classification --depths 10,20,30,40,50
```

The CLI is mainly a smoke-test and onboarding tool. For real use, plug in your own dataloaders.

## Supported Layer Patterns

ORKA currently handles the most common backbone layouts:

- `layer1` to `layer4` for ResNet-style models
- `stages.0`, `stages.1`, ... for stage-based models such as ConvNeXt
- `blocks.0`, `blocks.1`, ... for transformer-style backbones
- `features.0`, `features.1`, ... for feature-list architectures

## Repo Layout

```text
orka/
  core/
    extractor.py
    search.py
  cli.py
  models.py
examples/
  example_classification.py
  example_pose.py
tests/
docs/
```

## Release Scope

This repo is intended to be a **clean public library release**. A few important boundaries:

- It focuses on the reusable probing API, not the full paper pipeline.
- The example scripts use synthetic data so they can run anywhere.
- `detection` and `pose` tasks are treated as regression-style probes in this release.
- If you need benchmark-faithful evaluation, use your own task-specific metrics and datasets on top of the extracted features.

## Documentation

- [Installation](docs/INSTALLATION.md)
- [Compatibility](docs/COMPATIBILITY.md)
- [Quickstart](docs/QUICKSTART.md)
- [API Notes](docs/API.md)
- [Roadmap](docs/ROADMAP.md)
- [Contributing](CONTRIBUTING.md)
- [Launch Pack](LAUNCH_PACK.md)

## Development

Run tests:

```bash
pytest tests -v
```

Format and lint:

```bash
black orka tests examples
flake8 orka tests examples
```

## License

MIT. See [LICENSE](LICENSE).
