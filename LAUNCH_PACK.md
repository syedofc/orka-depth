# Launch Pack

This file contains the public-facing identity and announcement copy for the
live ORKA release.

## Live Release Status

- Repository: https://github.com/syedofc/orka-depth
- Release: https://github.com/syedofc/orka-depth/releases/tag/v1.0.0
- Default branch: `main`
- Latest public tag: `v1.0.0`

## Final Repository Choice

### GitHub Repository Name

```text
orka-depth
```

### Python Package Name

```text
orka-depth
```

### Display Name

```text
ORKA
```

## GitHub Metadata

### Repository Description

```text
PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.
```

### GitHub About Section

```text
PyTorch toolkit for intermediate feature-depth probing in frozen backbones.
```

### GitHub Topics

```text
pytorch
computer-vision
transfer-learning
representation-learning
feature-extraction
model-probing
deep-learning
research-tools
```

## README Tagline

```text
ORKA is a lightweight PyTorch toolkit for finding which intermediate feature depth of a frozen backbone works best for a downstream task.
```

## Commit And Tag History

### Initial Public Commit

```text
Prepare public release: ORKA v1.0.0
```

### Current Release Tag

```text
v1.0.0
```

## Release Copy

### Release Title

```text
ORKA v1.0.0
```

### Release Body

```markdown
ORKA v1.0.0 is the first public release of `orka-depth`, a lightweight PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.

Highlights:

- reusable feature extraction helpers for common backbone layouts
- lightweight depth search utilities
- CLI smoke tests for install verification
- cleaned examples, tests, and documentation
- compatibility guidance for Python, PyTorch, and torchvision versions

Notes:

- this release focuses on reusable probing utilities
- it is not positioned as a full paper reproduction repository
- classification is the clearest out-of-the-box path in the public package
- pose and detection are treated as regression-style probe flows in this release
```

## Suggested Pinned Issue

### Title

```text
Roadmap: ORKA public package priorities
```

### Body

```markdown
This issue tracks the public roadmap for ORKA.

Near-term priorities:

- better task hooks for user-defined metrics
- broader backbone support
- better real-data examples
- improved docs and probe workflows

The goal is to keep ORKA strong as a depth-probing toolkit before expanding scope.
```

## Copy-Paste Maintenance Commands

```bash
git remote add origin https://github.com/syedofc/orka-depth.git
git push -u origin main
git push origin v1.0.0
```

## Suggested LinkedIn Post

```text
I’ve open-sourced ORKA (`orka-depth`), a lightweight PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.

Instead of always assuming the final layer is best, ORKA helps compare candidate depths quickly with lightweight probes and a small public API.

The public release focuses on a clean, usable toolkit with docs, examples, tests, compatibility guidance, and install validation.

Repository: https://github.com/syedofc/orka-depth
Release: https://github.com/syedofc/orka-depth/releases/tag/v1.0.0
```

## Suggested X Post

```text
Released ORKA (`orka-depth`): a lightweight PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.

Includes:
- feature extraction helpers
- depth search utilities
- examples, tests, docs
- compatibility guidance

Repo: https://github.com/syedofc/orka-depth
```

## Suggested Reddit Or Community Post

```text
I’ve open-sourced ORKA (`orka-depth`), a small PyTorch toolkit for intermediate feature-depth probing in frozen backbones.

The focus is not full benchmark reproduction. The focus is a clean utility that helps compare candidate depths quickly before investing in a larger downstream training run.

Would especially appreciate feedback on:
- API clarity
- backbone support
- useful example tasks

Repo: https://github.com/syedofc/orka-depth
```

## Suggested Next Upgrades

1. Add one real-data example using a small torchvision dataset.
2. Add user-defined metric hooks so probing is easier for custom tasks.
3. Add stronger support for timm transformer backbones.
