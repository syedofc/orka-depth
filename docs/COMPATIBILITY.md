# Compatibility

This page summarizes the environment versions ORKA is designed around.

## Declared Minimum Versions

From package metadata:

| Component | Version |
|---|---|
| Python | `>=3.9` |
| torch | `>=1.13.0` |
| torchvision | `>=0.14.0` |
| numpy | `>=1.21.0` |
| tqdm | `>=4.64.0` |

## Intended Python Support

The repository is configured for:

- Python 3.9
- Python 3.10
- Python 3.11
- Python 3.12

These versions are also reflected in:

- `setup.py`
- `.github/workflows/tests.yml`
- `pyproject.toml`

## Recommended User Environment

If you want the least friction, start here:

| Component | Recommendation |
|---|---|
| Python | 3.10 or 3.11 |
| torch / torchvision | install as a matched pair from the official PyTorch selector |
| NumPy | current stable release compatible with your Torch install |

## Important Rule About Torch Versions

`torch` and `torchvision` should be installed together as a compatible pair.

Do not:

- upgrade only one of them
- mix pip and conda installs without care
- assume any random version combination will work

## Smoke Test After Install

Always run:

```bash
orka-validate
```

It reports:

- Python version
- torch version
- torchvision version
- NumPy version
- CUDA availability
- sample layer discovery

## If You Use CUDA

CUDA compatibility depends on your local GPU driver and the PyTorch build you install.

Best practice:

1. install `torch` and `torchvision` using the official PyTorch instructions for your CUDA version
2. install ORKA
3. run `orka-validate`

## Development Tool Versions

Current development extras:

| Tool | Minimum |
|---|---|
| black | `24.0.0` |
| build | `1.5.0` |
| flake8 | `7.0.0` |
| mypy | `1.8.0` |
| pytest | `8.0.0` |
| pytest-cov | `5.0.0` |
