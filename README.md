<div align="center">

# NASAB | نَسَب

**Code lineage attribution under limited evidence**

A research project exploring how to identify a code snapshot's direct predecessor, even when the true parent may be absent.

[العربية](#عن-المشروع) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Results](#research-results)

<img src="assets/lineage-hybrid.gif" alt="Animated lineage diagram showing a shared origin, a direct parent, a similar branch and the attribution decision" width="100%">

*Follow a code snapshot through the lineage and evidence comparison. The second illustrative scenario withholds the direct parent, leaving a similar branch and an abstention decision. [View the still illustration](assets/lineage-hybrid-poster.svg).*

</div>

## About

Code snapshots can look almost identical after different sequences of edits. NASAB studies how structural changes and additional evidence can help distinguish a direct predecessor from a similar alternative.

## How it works

1. **Observe** a query snapshot and four anonymous references.
2. **Compare** changes in code structure and request additional evidence within a fixed budget.
3. **Decide** whether to propose a direct parent or abstain when evidence is insufficient.

The research benchmark is designed to exclude repository identity and hidden ancestry from model inputs. That separation has not been independently verified.

## Research results

| Development metric | Recorded result |
| --- | --- |
| Precision at 35% recall | **89.19%** |
| False attribution among issued predictions | **10.81%** |
| Independent confirmation above 90% | Pending |

These figures describe the best recorded development run. Independent confirmation and superiority over the strongest baselines remain unproven. Results should not be treated as production guarantees.

## Quick start

Use Python 3.12 from the repository root. The public, standard-library examples do not require model weights, a GPU, or external data.

### 1. Finite candidate review (synthetic example)

```bash
python -m nasab.ask < examples/review.json
```

The input contains four illustrative candidate-link probabilities (basis points), correlation groups, a mixture parameter `rho`, a selection quota, previously observed Boolean answers and a remaining review budget. The CLI returns:

```json
{
  "query": 0,
  "probability": 0.52,
  "gain": 0.1840512,
  "quarantine": [0]
}
```

`query` is the next candidate to review, `probability` is its estimated positive probability, `gain` is the expected improvement in the planning objective, and `quarantine` is the model's current fixed-quota selection of candidate links. These are **synthetic priors**, not predictions from actual code snapshots. The finite Bayesian review model supports up to 16 links and a maximum review budget of three; it does not train an attribution classifier or provide a standalone abstention policy.

The actual historical code-attribution pipeline and its open-set evaluation are in `research/legacy/`. See [Research environment](#research-environment) for requirements and reproducibility limits.

### 2. Separate interval-panel optimizer

The fixed-panel optimizer selects items to remove to minimize worst-world remaining observed coverage. It is independent of code attribution.

```bash
python -m nasab < examples/interval.json
```

The example removes item `a` and retains five ticks of coverage. Rows are `[item_index, panel_index, start_tick, end_tick]`, using zero-based indices and exclusive end ticks. Optional constraints cover costs, retained-class quotas, retained groups and mandatory keeps/exclusions.

| Backend | When to use |
| --- | --- |
| `python` (default) | General exact branch-and-bound with optional node/time limits |
| `highs`, `cp` | General native solvers; require the optional dependencies |
| `ordered` | One world, consecutive carriers, no quotas or group minimum |
| `frontier` | One world, contiguous constrained classes, no group minimum |
| `budget`, `equal` | One world, exact class quotas, no group minimum; max or exact removal cost |

Install native solvers with `python -m pip install -r requirements-solvers.txt`. Example: `python -m nasab --backend cp < examples/interval.json`. Use `python -m nasab --help` for options. `OPTIMAL` means the configured objective was proved; `FEASIBLE` means an audited incumbent exists, `UNKNOWN` means no proof/solution is available within the limit, and `INFEASIBLE` means constraints cannot be satisfied. `PRIMARY_OPTIMAL` proves only the first objective, not all tie-breaks.

## Repository guide

| Path | Purpose |
| --- | --- |
| [nasab/](nasab/) | Finite Bayesian review, code-structure utilities, separate fixed-panel optimizer and CLIs |
| [examples/](examples/) | Small, reproducible synthetic JSON inputs |
| [research/](research/) | Research staging tools and guide |
| [research/legacy/](research/legacy/) | Preserved data, model, evaluation and experiment snapshots |
| [tests/](tests/) | Core and repository-layout checks |
| [assets/](assets/) | Workflow illustrations |
| [.github/workflows/](.github/workflows/) | Core and layout CI checks |

## Checks

```bash
python -m unittest discover -s tests -v
python -m compileall -q nasab research
```

Native backend tests are skipped unless both optional solvers are installed. To exercise them:

```bash
python -m pip install -r requirements-solvers.txt
python -m unittest tests.test_native -v
```

The tests compare optimizer decisions against exhaustive enumeration, check the finite review model against exact joint probabilities, and exercise CLI validation and snapshot staging. Passing them does not establish the historical attribution benchmark's precision.

## Research environment

The attribution research pipeline is separate from the fixed-panel optimizer. Its historical scripts use flat imports and relative paths. The staging command reconstructs that layout without changing the archived files.

```bash
python -m pip install -r requirements-research.txt
python -m research.run stage .research-workspace
```

See the [research guide](research/README.md) for running snapshots and tests, including an explicitly labeled artifact-free test subset. Some scripts require CUDA and local data or checkpoints in the staged workspace's `results/` directory. These artifacts are excluded, so the recorded research result cannot be reproduced from this release alone. Dependency versions are not locked. Reproducing the result would require the authorized dataset/split manifests, feature extraction and run configuration, checkpoint hashes and a pinned environment. No independent test-set or strongest-baseline result is claimed here.

This project remains experimental. A software license has not yet been selected.

## عن المشروع

نَسَب مشروع بحثي لدراسة إسناد مقاطع الكود إلى النسخة السابقة المباشرة عند محدودية الأدلة واحتمال غياب المصدر الحقيقي. يدرس البحث مقارنة التغيرات البنيوية واختيار الأدلة الإضافية ضمن ميزانية محددة، مع إمكانية الامتناع عن الإسناد. أداة تحسين تغطية الفترات المرفقة مستقلة عن مسار إسناد الكود.

بلغت الدقة على بيانات التطوير **89.19%** عند استرجاع **35%** من حالات الأب المباشر. ما زال التحقق المستقل وإثبات التفوق على المنافسين قيد الدراسة.
