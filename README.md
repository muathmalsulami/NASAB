<div align="center">

# NASAB | نَسَب

**Code lineage attribution under limited evidence**

A research project exploring how to identify a code snapshot's direct predecessor, even when the true parent may be absent.

[العربية](#عن-المشروع) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Results](#research-results)

<img src="assets/lineage-explainer.gif" alt="Animated code example comparing anonymous references and showing a proposal or abstention when candidate A is withheld" width="100%">

*Follow one code snapshot through observation, comparison and decision. The second illustrative scenario withholds candidate A to show why a similar reference may be insufficient. [View the still illustration](assets/lineage-explainer-poster.svg).*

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

## Project structure

| Path | Purpose |
| --- | --- |
| `nasab/` | Mathematical core and command-line interface |
| `serve91.py` | Research attribution inference and training |
| `mine52.py`, `mine83.py` | Research data preparation |
| `prepare52.py`, `prepare83.py` | Feature generation |
| `graph94.py`, `train96.py` | Later experimental models |
| `test_*.py` | Research component tests |
| `assets/` | Workflow illustration |

## Research environment

Research scripts use Python 3.12, Git, NumPy, SciPy, scikit-learn, LightGBM, RapidFuzz and PyTorch. Some training requires a CUDA GPU. Scripts expect locally prepared files and checkpoints in `results/`. Datasets, Git object caches and model weights are excluded from this source release, so the recorded result cannot be reproduced from this repository alone.

Run research scripts in a working copy because they may overwrite local results. This project remains experimental. A software license has not yet been selected.

## عن المشروع

نَسَب مشروع بحثي لدراسة إسناد مقاطع الكود إلى النسخة السابقة المباشرة عند محدودية الأدلة واحتمال غياب المصدر الحقيقي. يقارن التغيرات البنيوية ويختار الأدلة الإضافية ضمن ميزانية محددة، ويمكنه الامتناع عن الإسناد.

بلغت الدقة على بيانات التطوير **89.19%** عند استرجاع **35%** من حالات الأب المباشر. ما زال التحقق المستقل وإثبات التفوق على المنافسين قيد الدراسة.
