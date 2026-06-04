# Contributing

Thanks for considering a contribution to ORKA.

## Local Setup

```bash
pip install -e ".[dev]"
```

## Before Opening A PR

Run the basic checks:

```bash
pytest tests -v
black --check orka tests examples
flake8 orka tests examples
```

## What Helps Most

- bug fixes
- clearer docs
- better error messages
- support for additional backbone layouts
- tests for new behavior

## Style

- Keep the public API small and well documented.
- Prefer simple, explicit behavior over clever abstractions.
- Update the docs when behavior changes.

## Reporting Issues

When possible, include:

- the model architecture
- the layer name or depth values you tried
- the task type
- the exact error message
