# NASAB | نَسَب

**AI data lineage and evaluation integrity research**

NASAB explores how to attribute code snapshots to their direct predecessors under a fixed evidence budget, including cases where the true parent is missing.

## Current status

Experimental research. The strongest recorded development run reached **89.19% precision at 35% recall** (10.81% false attribution among issued predictions). This is a development result. Independent confirmatory superiority has not been established.

## Repository guide

- `nasab/` contains the Python mathematical core and command-line interface for fixed-panel optimization.
- `serve91.py` contains the research inference pipeline and training entry point.
- `train96.py`, `graph94.py` and related modules contain later experimental models.
- `mine52.py`, `mine83.py`, `prepare52.py` and `prepare83.py` build research features from pinned Git objects.
- `test_*.py` contains unit tests for the research components.

## Quick start

The fixed-panel core uses Python's standard library.

```bash
python -c "from nasab import Problem, solve; p=Problem(['a','b'],[60],[[(0,0,5,30),(1,0,10,15)]],1); print(solve(p))"
```

## Research environment

The research scripts require Python 3.12, Git, NumPy, SciPy, scikit-learn, LightGBM, RapidFuzz and PyTorch. Several training scripts require a CUDA GPU. They also expect locally generated feature panels and trained checkpoints under `results/`.

Datasets, Git object caches and trained weights are excluded from this source release. The recorded development metric cannot be reproduced from this source alone. Research scripts are exploratory and may overwrite local results. Run them in a working copy.

## Scope and limitations

The attribution benchmark uses a fixed candidate, anonymous code and a charged evidence budget. Repository identity and hidden ancestry are reserved for labels and evaluation. The 35% figure refers to recall of direct-parent cases. No video models are included.

This repository is an early research release. No software license has been selected yet.
