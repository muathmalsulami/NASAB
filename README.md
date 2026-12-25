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

The separate interval-panel optimizer selects a set of items to remove, minimizing the worst remaining observed interval coverage across supplied worlds. It uses the Python standard library and does not perform code attribution. From the repository root:

```bash
python -c "from nasab import Problem, solve; p=Problem(['a','b'],[60],[[(0,0,5,30),(1,0,10,15)]],1); print(solve(p))"
```

The `nasab.lineage` module provides a separate finite Bayesian review model for candidate links. The historical code-attribution pipeline requires local research features and trained checkpoints.

Optional native interval optimizers can be installed with `python -m pip install -r requirements-solvers.txt`. The CLI accepts JSON on standard input. Use `python -m nasab --help` for backend options and their constraints in the source.

For example, save this as `problem.json` and run `python -m nasab < problem.json` in a shell that supports input redirection.

```json
{"ids":["a","b"],"durations":[60],"worlds":[[[0,0,5,30],[1,0,10,15]]],"k":1}
```

Each world row contains an item index, panel index, start tick and end tick. The end tick is exclusive.

## Repository guide

| Path | Purpose |
| --- | --- |
| [nasab/](nasab/) | Standard-library fixed-panel optimizer and CLI |
| [research/](research/) | Research staging tools and guide |
| [research/legacy/](research/legacy/) | Preserved data, model, evaluation and experiment snapshots |
| [tests/](tests/) | Core and repository-layout checks |
| [assets/](assets/) | Workflow illustrations |
| [.github/workflows/](.github/workflows/) | Core and layout CI checks |

## Checks

```bash
python -m unittest discover -v
```

Native backend tests are skipped unless both optional solvers are installed.

## Research environment

The attribution research pipeline is separate from the fixed-panel optimizer. Its historical scripts use flat imports and relative paths. The staging command reconstructs that layout without changing the archived files.

```bash
python -m pip install -r requirements-research.txt
python -m research.run stage .research-workspace
```

See the [research guide](research/README.md) for running snapshots and tests. Some scripts require CUDA and local data or checkpoints in the staged workspace's `results/` directory. These artifacts are excluded, so the recorded research result cannot be reproduced from this release alone. Dependency versions are not locked.

This project remains experimental. A software license has not yet been selected.

## عن المشروع

نَسَب مشروع بحثي لدراسة إسناد مقاطع الكود إلى النسخة السابقة المباشرة عند محدودية الأدلة واحتمال غياب المصدر الحقيقي. يدرس البحث مقارنة التغيرات البنيوية واختيار الأدلة الإضافية ضمن ميزانية محددة، مع إمكانية الامتناع عن الإسناد. أداة تحسين تغطية الفترات المرفقة مستقلة عن مسار إسناد الكود.

بلغت الدقة على بيانات التطوير **89.19%** عند استرجاع **35%** من حالات الأب المباشر. ما زال التحقق المستقل وإثبات التفوق على المنافسين قيد الدراسة.
