# Roadmap

ORKA is strongest today as a **feature-depth probing toolkit**. The roadmap below keeps that identity clear while showing users where the project can grow.

## Current Strengths

Today ORKA is useful for:

- probing which intermediate layer works best for a downstream task
- comparing frozen-backbone representations across candidate depths
- building lightweight transfer-learning baselines quickly
- teaching or demonstrating representation analysis workflows

## Near-Term Improvements

These are the most realistic next upgrades for the public package:

### 1. Better task hooks

- plug-in evaluation callbacks for user-defined metrics
- cleaner support for classification, regression, and multi-output tasks
- explicit train/validation split helpers for probe workflows

### 2. Broader backbone support

- more robust handling of timm backbones
- better transformer block discovery
- model adapters for stage-heavy architectures

### 3. Better examples

- real-data examples for CIFAR or small torchvision datasets
- notebooks for layer probing and visualization
- side-by-side examples for CNNs and transformer backbones

## Mid-Term Potential

If maintained well, ORKA could become a practical tool for:

- research groups doing frozen-backbone benchmarking
- students comparing representation quality across model families
- internal model diagnostics before costly fine-tuning runs
- fast architecture triage in vision experiments

## Longer-Term Potential

These are meaningful but larger expansions:

- benchmark-faithful task integrations
- richer probe heads and regularization options
- layer- or token-level visualization tools
- automated report generation for depth sweeps
- tighter integration with timm and experiment trackers

## What ORKA Should Not Try To Be Too Early

To keep the repo credible, it should avoid pretending to be:

- a full production inference stack
- a general-purpose detection framework
- a complete paper reproduction suite
- a huge adaptive-systems platform

The better path is:

1. be excellent at depth probing
2. gain trust through clarity and reliability
3. expand only where there is clear user value
