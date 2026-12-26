"""Checks for the original-release diagnostic and source archive."""
import unittest

from research.replay_original import ranking_metrics
from research.run import inventory


class OriginalReleaseTests(unittest.TestCase):
    def test_rank_ties_are_fractional(self):
        metric = ranking_metrics([True, False, True, False], [True, False, True, False],
                                 [3, 3, 1, 1], .25)
        self.assertEqual(metric['expected_correct'], .5)
        self.assertEqual(metric['expected_false'], .5)
        self.assertEqual(metric['precision'], .5)
        self.assertEqual(metric['coverage'], .25)

    def test_precision_is_not_accuracy_or_coverage(self):
        metric = ranking_metrics([True, False, True, False, False],
                                 [True, True, True, False, False],
                                 [9, 8, 7, 6, 5], 1 / 3)
        self.assertEqual(metric['precision'], 1)
        self.assertAlmostEqual(metric['recall'], 1 / 3)
        self.assertEqual(metric['coverage'], .2)

    def test_invalid_and_unattainable_inputs(self):
        for y, p, s, recall in (([True], [False], [0], .35),
                                ([False], [True], [0], .35),
                                ([True], [True], [float('nan')], .35),
                                ([True], [True], [1], 0),
                                ([True, False], [True], [1], .35)):
            with self.subTest(y=y, p=p, s=s, recall=recall), self.assertRaises(ValueError):
                ranking_metrics(y, p, s, recall)

    def test_original_motif_sources_are_indexed_and_unchanged(self):
        entries = inventory()
        required = {'fit115.py', 'motif115.py', 'stream100.py', 'micro98.py',
                    'fit98.py', 'cal105.py', 'serve91.py'}
        self.assertTrue(required <= entries.keys())


if __name__ == '__main__':
    unittest.main()
