# Research snapshots

The research pipeline is separate from the standard-library optimizer in `nasab/`. Its original scripts use flat imports and relative paths, and some historical experiments record file hashes. The snapshots are therefore preserved without editing their contents.

## Layout

| Directory | Contents |
| --- | --- |
| `legacy/entrypoints/` | Selected historical research scripts |
| `legacy/data/` | Data preparation and feature extraction |
| `legacy/models/` | Model and training snapshots |
| `legacy/evaluation/` | Evaluation and replay scripts |
| `legacy/experiments/` | Other historical experiments |
| `legacy/utilities/` | Shared helpers |
| `legacy/tests/` | Original research tests |
| `legacy/index.json` | Original filenames, locations, and normalized SHA-256 hashes |

## Running a snapshot

From the repository root with Python 3.12:

```bash
python -m research.run stage .research-workspace
python -m research.run run .research-workspace serve91.py
python -m research.run test .research-workspace
```

Staging reconstructs the original flat layout without altering the snapshots. It verifies the indexed hashes, refuses to overwrite different files or symlinked destinations, and preflights destination paths before copying. Use a fresh staging directory after changing the `nasab/` package. Put the required local `results/` data and checkpoints in the staged workspace before running research scripts. The `serve91.py` example trains and writes artifacts to `results/`; use a separate workspace for each experiment. The runner executes the original script as written. Some snapshots only define functions and do not perform an experiment when run directly.

Install research dependencies with `python -m pip install -r requirements-research.txt`. The file lists dependencies without version locks. Some scripts require CUDA and locally prepared artifacts. The original research tests may also require those artifacts. The published repository alone cannot reproduce the recorded research result.

The index hashes normalize CRLF to LF. Staging copies the checkout's original bytes. Historical lock files may depend on the original platform's line endings and are not rewritten.

## Reproducibility boundary

The source archive is not a complete benchmark release. A reproducible run requires the authorized datasets, exact train/development/test split identifiers, generated features, configuration/seeds, dependency versions and model checkpoint hashes. Do not use the synthetic examples or core optimizer checks as evidence for the reported development precision. A fresh clone can stage and inspect the archive, but training/evaluation scripts can fail until the local artifacts are supplied.

### Artifact-free historical checks

After installing the research dependencies, use `python -m research.run test .research-workspace --self-contained` to run the synthetic/unit checks. The runner explicitly lists four tests excluded from this mode because they depend on unpublished `results/` artifacts: `support61_36.npz`, `large52.jsonl`, `all79_0_13.pt`, and `full80_000.npz`. The default `test` command still runs all historical tests, including the artifact-dependent ones. This subset is not the attribution benchmark and cannot establish its performance.
