# Installation

## Requirements

- Python 3.9+
- PyTorch
- torchvision

ORKA is intentionally lightweight and depends only on a small core stack.

## Install From Source

From the repository root:

```bash
pip install -e .
```

Install development tools:

```bash
pip install -e ".[dev]"
```

## Version Matrix

Minimum declared package versions:

| Package | Minimum |
|---|---|
| Python | 3.9 |
| torch | 1.13.0 |
| torchvision | 0.14.0 |
| numpy | 1.21.0 |
| tqdm | 4.64.0 |

Recommended starting point:

| Component | Recommended |
|---|---|
| Python | 3.10 or 3.11 |
| torch / torchvision | Use a matched pair from the official PyTorch install selector |

CI / intended support:

- Python 3.9
- Python 3.10
- Python 3.11
- Python 3.12

The safest rule is simple: install `torch` and `torchvision` together first, then install ORKA.

## Verify The Install

```bash
orka-validate
```

You should see:

- ORKA version
- Python version
- torch version
- torchvision version
- NumPy version
- whether CUDA is available
- a few sample layers discovered from a smoke-test model

## CUDA Notes

ORKA will use CUDA when available if you pass `device="cuda"` or choose `auto` in the CLI. If CUDA is unavailable, it falls back to CPU.

Because CUDA compatibility depends on your machine, install PyTorch first using the official PyTorch instructions for your CUDA version, then install ORKA on top.

## Common Problems

### `ModuleNotFoundError: No module named 'orka'`

Make sure you installed the package from the repository root:

```bash
pip install -e .
```

### `RuntimeError` during depth search

Most often this means one of:

- the selected layer name is not valid for the model
- the dataloader produced zero batches
- the labels are not compatible with the selected task type

Try `orka-validate` first, then test a small synthetic probe with `orka-find`.

### `torchvision` import or operator mismatch errors

This usually means `torch` and `torchvision` are from incompatible versions or channels.

Fix:

1. remove both packages
2. reinstall them together using the official PyTorch selector
3. run `orka-validate`
