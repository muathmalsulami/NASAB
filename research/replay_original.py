"""Read-only replay of the designated original NASAB development score (91 + 115).

Requires the original saved feature/prediction artifacts; no training, downloads,
repository acquisition, writes, or access to a confirmation/test set.
"""
import argparse
import json
import math
from pathlib import Path

DEVELOPMENT_TAGS = ('36', '36b', '36c', '37', '37b', '38', '38b', '39', '39b')
DEVELOPMENT_CASES = 16028
PARENT_PRESENT_CASES = 4007
MOTIF_WEIGHT = 0.25
COLD_GATE = -2
RECALL = 0.35


def ranking_metrics(correct, parent_present, score, recall=RECALL):
    """Expected precision/coverage at a fixed recall with ties randomized.

    This is a retrospective ranking diagnostic requiring development labels,
    not a deployable threshold or an accuracy measurement.
    """
    correct = tuple(bool(x) for x in correct)
    present = tuple(bool(x) for x in parent_present)
    score = tuple(float(x) for x in score)
    n = len(correct)
    if not n or len(present) != n or len(score) != n:
        raise ValueError('correct, parent_present and score must have the same nonzero length')
    if not 0 < recall <= 1 or not all(math.isfinite(s) for s in score):
        raise ValueError('recall must be in (0, 1] and scores finite')
    if any(y and not p for y, p in zip(correct, present)):
        raise ValueError('a correct direct parent requires parent presence')
    target = recall * sum(present)
    if target <= 0 or target > sum(correct):
        raise ValueError('requested recall is not attainable')
    order = sorted(range(n), key=lambda i: -score[i])
    tp = fp = pos = 0
    while pos < n:
        end = pos + 1
        while end < n and score[order[end]] == score[order[pos]]:
            end += 1
        good = sum(correct[i] for i in order[pos:end])
        bad = end - pos - good
        if good and tp + good >= target:
            errors = fp + (target - tp) / good * bad
            issued = target + errors
            return {'recall': recall, 'precision': target / issued,
                    'false_attribution': errors / issued, 'coverage': issued / n,
                    'expected_correct': target, 'expected_false': errors}
        tp += good
        fp += bad
        pos = end
    raise ValueError('requested recall is not attainable')


def replay(results):
    import numpy as np

    path = Path(results)
    labels = []
    depths = []
    for tag in DEVELOPMENT_TAGS:
        with np.load(path / f'graphs41_{tag}.npz', allow_pickle=False) as archive:
            y, d = archive['y'], archive['d']
            if y.ndim != 1 or d.shape != y.shape or y.dtype.kind != 'b' or d.dtype.kind not in 'iu':
                raise ValueError(f'invalid development label/depth arrays for {tag}')
            labels.append(y)
            depths.append(d)
    y, d = np.concatenate(labels), np.concatenate(depths)
    if len(y) != DEVELOPMENT_CASES or int((d == 1).sum()) != PARENT_PRESENT_CASES:
        raise ValueError('artifacts do not match the designated development panel size')
    with np.load(path / 'dev91.npz', allow_pickle=False) as archive:
        base = archive['score']
    with np.load(path / 'dev115.npz', allow_pickle=False) as archive:
        motifs = archive['scores']
    cold = np.load(path / 'cold64.npy', allow_pickle=False)
    if base.shape != (len(y),) or cold.shape != base.shape or motifs.shape != (4, 3, len(y)):
        raise ValueError('score arrays do not match the four-seed/three-checkpoint development release')
    if any(a.dtype.kind not in 'iuf' or not np.isfinite(a).all() for a in (base, cold, motifs)):
        raise ValueError('score arrays must contain finite numeric values')
    gate = cold >= COLD_GATE
    corrected = base + MOTIF_WEIGHT * gate * motifs.mean((0, 1))
    return {'scope': 'historical development ranking; not independent confirmation',
            'cases': len(y), 'parent_present': int((d == 1).sum()),
            'gate_active': int(gate.sum()),
            'baseline_91': ranking_metrics(y, d == 1, base),
            'original_115': ranking_metrics(y, d == 1, corrected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='the original, locally retained results directory')
    args = parser.parse_args(argv)
    try:
        out = replay(args.results)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
