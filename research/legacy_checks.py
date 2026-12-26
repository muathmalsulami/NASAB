"""Run staged legacy tests without silently hiding artifact-dependent cases."""
import sys
import unittest

# These preserved tests exercise external, unpublished artifacts. This list
# is explicit so a self-contained run cannot accidentally hide new failures.
ARTIFACT_TESTS = {
    'test_cap82.BudgetTest.test_cost': 'results/support61_36.npz',
    'test_contrast84.Consistency.test_pairs': 'results/large52.jsonl',
    'test_ordinal80.Tests.test_model': 'results/all79_0_13.pt',
    'test_ordinal80.Tests.test_trajectories': 'results/full80_000.npz',
}


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def select_self_contained(suite):
    tests = list(flatten(suite))
    ids = {test.id() for test in tests}
    missing = ARTIFACT_TESTS.keys() - ids
    if missing:
        raise RuntimeError('Expected archived tests were not discovered: ' + ', '.join(sorted(missing)))
    for name, artifact in sorted(ARTIFACT_TESTS.items()):
        print(f'Excluded explicitly: {name} (requires at least {artifact})', file=sys.stderr)
    return unittest.TestSuite(test for test in tests if test.id() not in ARTIFACT_TESTS)


def main():
    # The runner launches this script with the staged workspace as cwd.
    sys.path.insert(0, './')
    suite = unittest.defaultTestLoader.discover('.', pattern='test_*.py')
    # Import failures must be reported, not converted to exclusions.
    if unittest.defaultTestLoader.errors:
        unittest.TextTestRunner(verbosity=2).run(suite)
        return 1
    try:
        suite = select_self_contained(suite)
    except RuntimeError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
