# Release Notes

## v1.0.1

ORKA v1.0.1 is a metadata and citation update release for `orka-depth`,
prepared specifically to support cleaner archival and DOI minting workflows.

Repository:

- https://github.com/syedofc/orka-depth

Release highlights:

- improved `CITATION.cff` metadata with real author information
- added ORCID and affiliation for research attribution
- added `.zenodo.json` metadata for Zenodo software archiving
- aligned the software version metadata with the DOI-ready release tag

Included in this release:

- GitHub citation metadata for the repository landing page
- Zenodo-specific software metadata for release archiving
- updated version metadata for the public package

Practical scope:

- this is a metadata-focused patch release
- it keeps the same software scope as `v1.0.0`
- it is the recommended release to archive for DOI generation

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
