# Launch Pack

This file contains the final public-facing identity and copy for the ORKA release.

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

This gives you:

- a clear GitHub name
- a consistent install/package name
- a short human-facing project name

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

Use these:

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
ORKA is a lightweight PyTorch toolkit for intermediate feature-depth probing in frozen backbones.
```

## First Commit

### Commit Message

```text
Prepare public release: ORKA v1.0.0
```

### Optional Slightly More Descriptive Version

```text
Prepare public release: ORKA v1.0.0 depth-probing toolkit
```

## Suggested Repository Visibility

```text
Public
```

## Suggested Default Branch

```text
main
```

## Suggested First Release

### Tag

```text
v1.0.0
```

### Title

```text
ORKA v1.0.0
```

### Release Body

```markdown
Initial public release of ORKA, a lightweight PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.

Highlights:

- feature extraction helpers for common backbone layouts
- lightweight depth search utilities
- CLI smoke tests for install verification
- examples, tests, and documentation
- compatibility guidance for Python, PyTorch, and torchvision versions
- clean public package structure focused on usability

Notes:

- this release focuses on reusable probing utilities
- it is not positioned as a full paper reproduction repository
- classification is the most direct supported probe setting in the current public package
- pose and detection are treated as regression-style probe paths in this release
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

## Copy-Paste Publish Commands

Replace `YOUR_USERNAME` once:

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

## Suggested LinkedIn Post

```text
I’ve open-sourced ORKA, released as orka-depth: a lightweight PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.

Instead of always assuming the final layer is best, ORKA helps compare candidate depths quickly with lightweight probes.

The public release focuses on a clean, usable toolkit with docs, examples, tests, compatibility guidance, and install validation.

Repository: <repo-link>
```

## Suggested X / Twitter Post

```text
Released ORKA (`orka-depth`): a lightweight PyTorch toolkit for probing which intermediate feature depth of a frozen backbone works best for a downstream task.

Includes:
- feature extraction helpers
- depth search utilities
- examples, tests, docs
- compatibility guidance

Repo: <repo-link>
```

## Suggested Reddit / Community Post

```text
I’ve open-sourced ORKA (`orka-depth`), a small PyTorch toolkit for intermediate feature-depth probing in frozen backbones.

The focus is not full benchmark reproduction. The focus is a clean utility that helps compare candidate depths quickly before investing in a larger downstream training run.

Would especially appreciate feedback on:
- API clarity
- backbone support
- useful example tasks

Repo: <repo-link>
```

## Suggested First Three Follow-Up Tasks

1. Add one real-data example using a small torchvision dataset.
2. Add user-defined metric hooks so probing is easier for custom tasks.
3. Add stronger support for timm transformer backbones.
