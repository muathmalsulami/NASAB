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

## Designated original revision (91 + 115)

The earlier base research estimator is `serve91.py`. The designated original revision adds the edit-motif correction implemented in `stream100.py`, `motif115.py`, and `fit115.py`, with the import dependencies `micro98.py`, `fit98.py` and `cal105.py`. The six added snapshots come from the retained original source copy and are indexed by normalized SHA-256 without rewriting their contents. The `cal105.py` helper supplies the development tags and results path; its separate exploratory calibration routine is not required for this score. Later experimental models are outside the published release.

The original prediction is the saved base score plus `0.25 * (cold >= -2) * mean(motif_scores, axis=(0, 1))`. The motif array has four seeds, three checkpoints per seed, and 16,028 development rows. The correction gate is distinct from the final decision or abstention threshold. The underlying metric is precision at a fixed recall, with fractional handling of score ties, as defined in `metrics17.py`.

### Read-only measurement replay

```bash
python -m pip install numpy
python -m research.replay_original /path/to/original/results
```

The required files in that directory are `dev91.npz` (`score`), `dev115.npz` (`scores`), `cold64.npy`, and the nine `graphs41_{tag}.npz` development panels (`y`, `d`), where `tag` is one of `36`, `36b`, `36c`, `37`, `37b`, `38`, `38b`, `39`, `39b`. No test/confirmation panel is read, and no output files are written. The original retained artifacts produced 89.19% baseline precision and 89.25% after the motif correction at recall 35%; the reference panels contain 16,028 cases, 4,007 with a present direct predecessor. These artifacts are not distributed in the repository. The replay is not a complete retraining or a measured independent validation.

### Training-source inspection

Stage into a **disposable working copy**, because historical training scripts write derived artifacts and checkpoints. The original feature generator reads pinned local source objects via the historical relative layout (`../../work/git12`), `large52.jsonl`, and the older feature panels. With the matching authorized artifacts already prepared, the original sequence is `stream100.py`, `motif115.py`, then `fit115.py`; the last requires CUDA, the `counter70.npz` priors, `cold64.npy`, the base `dev91.npz`, and the original labeled training and development panels. `motif115.py` fits the owner-fold motif rates before building features; `fit115.py` calls the feature builder and writes the selected checkpoints and development scores. Do not run these directly in a preserved original research directory. Dependencies and all upstream data/checkpoints remain subject to their original rights and reproducibility constraints.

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
