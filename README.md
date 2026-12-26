<div align="center">

# NASAB | نَسَب

**Code lineage attribution under limited evidence**

A research project exploring how to identify a code snapshot's direct predecessor, even when the true parent may be absent.

[**Try NASAB Lab**](https://muathmalsulami.github.io/nasab-lab/) · [العربية](#عن-المشروع) · [How it works](#how-it-works) · [Quick start](#quick-start) · [Results](#research-results)

<img src="assets/nasab-research-cover.png" alt="NASAB research illustration: four candidate revisions, a two-file query, structural edit motifs, and a decision to propose a direct parent or abstain. Historical development precision 89.25% at 35% recall on 16,028 development cases; independent confirmation pending." width="100%">

*Illustrative overview of the original research. [Watch the animated lineage walkthrough](#animated-walkthrough).*

</div>

## Try NASAB Lab

[Open the browser-based evidence explorer](https://muathmalsulami.github.io/nasab-lab/). Compare two query files with four candidate revisions, inspect actual line and token differences, or reveal the known history of an illustrative parent-present or parent-absent example. Processing stays in browser memory; the explorer does not execute or upload your code. It is an educational tool, not an execution of the trained NASAB estimator, and does not rank candidates or report probabilities. Historical development metrics do not apply to this tool.

**بالعربية:** [جرّب مختبر نسب](https://muathmalsulami.github.io/nasab-lab/) لمقارنة ملفاتك واستكشاف الفروق داخل المتصفح؛ ليس تشغيلًا لنموذج الإسناد المدرب.

## About

Code snapshots can look almost identical after different sequences of edits. NASAB investigates **direct-parent attribution under an evidence budget**: is the candidate the immediate predecessor of the query, a similar but more distant revision, or is there insufficient evidence? The research works on candidate panels, not general repository history reconstruction or plagiarism detection.

## Animated walkthrough

<img src="assets/nasab-lineage-explainer.gif" alt="Four-stage animated walkthrough of a synthetic code lineage example: the query and four candidates; B and C each match one file but D is the constructed direct parent; the direct parent is withheld; the research can propose a supported candidate or abstain." width="100%">

*18-second silent loop showing the two built-in NASAB Lab examples. The parent labels are known synthetic history, not predictions of the trained NASAB estimator. [Earlier illustration](assets/lineage-hybrid-poster.svg) · [Text explanation](#how-it-works).*

## How it works

1. **Observe:** a query represented by two source files and four anonymous candidate references. The true direct predecessor may be absent from the panel.
2. **Compare:** score structural and edit-pattern evidence. Select a candidate for review and acquire additional observable context under a shared auxiliary-read budget.
3. **Refine:** the designated original revision adds a small gated correction learned from local edit motifs. It uses anonymized syntax/identifier-shape patterns and recurrence across the two file changes, with owner-grouped training folds. The four-seed, three-checkpoint motif correction is averaged and weighted by 0.25 when the initial cold score is at least −2. The underlying historical estimator and acquisition policy are preserved.
4. **Rank / abstain:** use the evidence score to prioritize candidates. Low confidence can lead to abstention; no prediction certifies ancestry by itself.

The original development protocol is designed to separate repository owners and hide ancestry labels from prediction inputs. Different owners can share Git history, so owner separation alone does not certify family-independent validation. The original development figures below are historical diagnostics, not an independent superiority or deployment claim.

## Research results

| Development metric | Earlier baseline (91) | Designated original revision (91 + 115) |
| --- | ---: | ---: |
| Precision at 35% recall | 89.19% | **89.25%** |
| False attribution among issued predictions | 10.81% | **10.75%** |
| Coverage of all development cases at that operating point | 9.81% | 9.80% |

Measured on **16,028 development cases**, including **4,007** where the direct predecessor is present. The recall target and tie-adjusted ranking metric use the development labels; 89.25% is **precision, not overall accuracy** and not a prevalidated operational threshold. The 0.06 percentage-point difference is an observed development improvement, not evidence of statistical significance. Independent confirmation remains pending; no goal above 90% or superiority over the strongest baselines is claimed.

The metric was recalculated from the retained original prediction artifacts. The [original baseline replay](research/README.md#designated-original-revision-91--115) describes exactly how it is combined. Only source and public examples are included here; trained weights, data, and subsequent research experiments are not included.

## Quick start

Use Python 3.12 from the repository root. To verify the **historical original development score**, use the read-only replay if you already have the matching, authorized result files:

```bash
python -m research.replay_original /path/to/original/results
```

A fresh public clone alone cannot reproduce the historical score. The following runnable examples are separate numerical research utilities; they do not require model weights, a GPU, or external data.

### 1. Finite candidate review (synthetic example)

```bash
python -m nasab.ask < examples/review.json
```

On Windows PowerShell: `Get-Content -Raw examples/review.json | py -3.12 -m nasab.ask`.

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

On Windows PowerShell: `Get-Content -Raw examples/interval.json | py -3.12 -m nasab`.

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
| [research/](research/) | Research staging, original-score replay and guide |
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

تعالج النسخة الأصلية المحسّنة ملفّي كود ضمن لقطة الاستعلام وأربعة مراجع مرشحة، وتدرس أنماط التعديلات الدقيقة لتصحيح ترتيب الأدلة. بلغت **دقة الإسناد (Precision) 89.25% عند استرجاع (Recall) 35%**، مقارنة بـ89.19% للنسخة المرجعية السابقة، على 16,028 حالة تطوير. نسبة الإسناد الخاطئ بين القرارات الصادرة 10.75%، والتغطية نحو 9.80% من الحالات كلها عند نقطة القياس هذه.

هذه أرقام ترتيب على بيانات التطوير وليست دقة عامة أو نتيجة اختبار تأكيدي مستقل. اختلاف مالكي المستودعات لا يضمن استقلال تاريخ Git، لذلك لا ندّعي تحققًا مستقلًا أو تفوقًا نهائيًا. يتضمن المستودع كود الإصدار الأصلي؛ البيانات والأوزان والتجارب اللاحقة غير مرفوعة.
