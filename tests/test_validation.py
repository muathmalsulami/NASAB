"""Regression tests for public input contracts and decision reports."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from nasab import Problem, bits
from nasab.ask import recommend
from nasab.core import compile_atoms, loss
from nasab.equal import equal
from nasab.lineage import Lineage, play
from nasab.report import report
from research.run import stage

ROOT = Path(__file__).resolve().parents[1]


def run_cli(module, data, *args):
    return subprocess.run([sys.executable, '-m', module, *args], cwd=ROOT,
                          input=data, capture_output=True, text=True, timeout=10)


class ValidationTests(unittest.TestCase):
    def test_problem_malformed_shapes_are_clear(self):
        base = dict(ids=['a'], durations=[10], worlds=[[]], k=0)
        for change in (dict(ids=None), dict(durations=None), dict(worlds=None),
                       dict(worlds=[[8]]), dict(keep=None), dict(quotas=[]),
                       dict(quotas={'x': 4}), dict(quotas={'x': '12'})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Problem(**(base | change))
        with self.assertRaises(ValueError):
            next(bits(-1))

    def test_retained_classes_include_unconstrained_and_empty_classes(self):
        p = Problem(['a', 'b', 'c'], [10], [[]], 1, classes=['alpha', 'beta', 'gamma'],
                    quotas={'absent': (0, 0)}, exclude=[0])
        self.assertEqual(report(p)['retained_classes'],
                         {'absent': 0, 'alpha': 0, 'beta': 1, 'gamma': 1})

    def test_nested_and_touching_intervals(self):
        rows = [(0, 0, 0, 8), (0, 0, 2, 5), (1, 0, 4, 10), (0, 0, 8, 9)]
        atoms = (compile_atoms(rows),)
        self.assertEqual(loss(atoms, 0), (10,))
        self.assertEqual(loss(atoms, 1), (6,))
        self.assertEqual(loss(atoms, 2), (9,))
        self.assertEqual(loss(atoms, 3), (0,))

    def test_equal_zero_time_returns_unknown(self):
        p = Problem(['a', 'b'], [10], [[]], 1, quotas={'all': (1, 1)})
        result = equal(p, exact_cost=1, seconds=0)
        self.assertEqual(result['status'], 'UNKNOWN')
        self.assertNotIn('mask', result)

    def test_lineage_budget_and_evidence_errors(self):
        model = Lineage([1000, 6000], ['a', 'a'], 0, 1)
        for call in (lambda: model.batch(-1), lambda: model.batch(3),
                     lambda: model.suggest({}, 3), lambda: model.suggest([], 0),
                     lambda: model.ec2(3, 0), lambda: model.plan('bad', 0, 1),
                     lambda: play(model, lambda i: False, method='typo', budget=0)):
            with self.assertRaises(ValueError):
                call()
        self.assertEqual(model.batch(0), ())
        self.assertIsNone(model.suggest({}, 0)['query'])

    def test_importing_cli_does_not_parse_process_arguments(self):
        run = subprocess.run([sys.executable, '-c', 'import nasab.__main__', '--bogus'],
                             cwd=ROOT, text=True, capture_output=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stderr)

    def test_malformed_cli_input_has_no_traceback(self):
        for module in ('nasab', 'nasab.ask', 'nasab.verify'):
            for data in ('[]', '{"x": 1, "x": 2}', '{"x": NaN}', '{}', '{'):
                with self.subTest(module=module, data=data):
                    run = run_cli(module, data)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn('error:', run.stderr)
                    self.assertNotIn('Traceback', run.stderr)
                    self.assertEqual(run.stdout, '')

    def test_examples_and_verify_entrypoint(self):
        for module, example in (('nasab', 'interval.json'), ('nasab.ask', 'review.json')):
            with self.subTest(module=module):
                data = (ROOT / 'examples' / example).read_text()
                run = run_cli(module, data)
                self.assertEqual(run.returncode, 0, run.stderr)
                result = json.loads(run.stdout)
                if module == 'nasab':
                    self.assertEqual(result['drop'], ['a'])
                    self.assertEqual(result['ticks'], [5])
                else:
                    self.assertEqual(result, recommend(json.loads(data)))
                    self.assertEqual(result['query'], 0)
                    self.assertAlmostEqual(result['probability'], 0.52)
        data = dict(carriers=[1, 2], blocks=[[[0, 1], 1]], tables=[[1, 2, 3, 4]], remaining=1)
        run = run_cli('nasab.verify', json.dumps(data))
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(json.loads(run.stdout)['query'], (0, 1))

    def test_staging_conflict_checks_all_destinations_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            (workspace / 'nasab').write_text('do not overwrite')
            with self.assertRaises(ValueError):
                stage(workspace)
            self.assertEqual(list(workspace.iterdir()), [workspace / 'nasab'])

    def test_staging_cannot_write_into_git_metadata(self):
        with self.assertRaises(ValueError):
            stage(ROOT / '.git' / 'nasab-stage-test')


if __name__ == '__main__':
    unittest.main()
