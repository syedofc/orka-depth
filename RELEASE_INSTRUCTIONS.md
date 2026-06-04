# Release Instructions

## Local Checklist

```bash
pip install -e ".[dev]"
pytest tests -v
black --check orka tests examples
flake8 orka tests examples
orka-validate
```

## Build A Distribution

```bash
python -m build
```

Artifacts will appear in `dist/`.

## Before Publishing

- update version in `orka/version.py`
- review `README.md`
- verify the examples still run
- make sure package metadata in `setup.py` is still correct
- review [LAUNCH_PACK.md](LAUNCH_PACK.md) and paste the final repo metadata

## If Git Identity Is Not Configured

Run this once before the first commit:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## Final Publish Sequence

```bash
git init
git branch -M main
git add .
git commit -m "Prepare public release: ORKA v1.0.0"
git remote add origin https://github.com/YOUR_USERNAME/orka-depth.git
git push -u origin main
git tag v1.0.0
git push origin v1.0.0
```
