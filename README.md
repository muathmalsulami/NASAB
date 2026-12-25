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

The research benchmark keeps repository identity and hidden ancestry out of model inputs.

## Research results

| Development metric | Recorded result |
| --- | --- |
| Precision at 35% recall | **89.19%** |
| False attribution among issued predictions | **10.81%** |
| Independent confirmation above 90% | Pending |

These figures describe the best recorded development run. Independent confirmation and superiority over the strongest baselines remain unproven. Results should not be treated as production guarantees.

## Quick start

The included fixed-panel mathematical optimizer runs with the Python standard library. From the repository root:

```bash
python -c "from nasab import Problem, solve; p=Problem(['a','b'],[60],[[(0,0,5,30),(1,0,10,15)]],1); print(solve(p))"
```

The attribution research pipeline is separate and requires local research features and trained checkpoints.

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
python -m unittest discover -s tests -v
```

## Research environment

The attribution research pipeline is separate from the fixed-panel optimizer. Its historical scripts use flat imports and relative paths. The staging command reconstructs that layout without changing the archived files.

```bash
python -m pip install -r requirements-research.txt
python -m research.run stage .research-workspace
```

See the [research guide](research/README.md) for running snapshots and tests. Some scripts require CUDA and local data or checkpoints in the staged workspace's `results/` directory. These artifacts are excluded, so the recorded research result cannot be reproduced from this release alone. Dependency versions are not locked.

This project remains experimental. A software license has not yet been selected.

## عن المشروع

نَسَب مشروع بحثي لدراسة إسناد مقاطع الكود إلى النسخة السابقة المباشرة عند محدودية الأدلة واحتمال غياب المصدر الحقيقي. يقارن التغيرات البنيوية ويختار الأدلة الإضافية ضمن ميزانية محددة، ويمكنه الامتناع عن الإسناد.

بلغت الدقة على بيانات التطوير **89.19%** عند استرجاع **35%** من حالات الأب المباشر. ما زال التحقق المستقل وإثبات التفوق على المنافسين قيد الدراسة.
