# Release Notes

## v1.0.2

ORKA v1.0.2 is a Zenodo-trigger patch release for `orka-depth`, published to
ensure the repository emits a fresh GitHub release event for DOI archival.

Repository:

- https://github.com/syedofc/orka-depth

Release highlights:

- bumps the public software version to `1.0.2`
- preserves the DOI-ready citation and Zenodo metadata added in `v1.0.1`
- provides a fresh release snapshot for Zenodo ingestion

Practical scope:

- this is a release-trigger patch
- it does not change the software scope of ORKA
- it is the recommended release to use for Zenodo DOI minting

Quick start:

```bash
pip install "git+https://github.com/syedofc/orka-depth.git"
orka-validate
```

Verified release environment:

- Python `3.12.11`
- torch `2.9.1+cu128`
- torchvision `0.24.1+cu128`

For fuller version guidance, see
https://github.com/syedofc/orka-depth/blob/main/docs/COMPATIBILITY.md
