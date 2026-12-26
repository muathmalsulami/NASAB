from fractions import Fraction
from itertools import product
from math import prod
import unittest

from nasab.lineage import D, Lineage


def joint_probability(probs, groups, rho, world):
    probability = Fraction(1)
    for group in dict.fromkeys(groups):
        members = [i for i, g in enumerate(groups) if g == group]
        independent = prod(Fraction(probs[i] if world[i] else D - probs[i], D)
                           for i in members)
        low = max([0] + [probs[i] for i in members if not world[i]])
        high = min([D] + [probs[i] for i in members if world[i]])
        shared = Fraction(max(0, high - low), D)
        probability *= Fraction(D - rho, D) * independent + Fraction(rho, D) * shared
    return probability


class LineageTests(unittest.TestCase):
    def test_posteriors_match_enumerated_joint(self):
        probs, groups = [1700, 6200, 8100, 4300], ["a", "a", "b", "b"]
        for rho in (0, 3700, 9999):
            model = Lineage(probs, groups, rho, quota=2)
            worlds = [(w, joint_probability(probs, groups, rho, w))
                      for w in product((0, 1), repeat=len(probs))]
            self.assertEqual(sum(v for _, v in worlds), 1)
            for known in range(1 << len(probs)):
                for yes in range(1 << len(probs)):
                    if yes & ~known:
                        continue
                    compatible = [(w, v) for w, v in worlds
                                  if all(w[i] == (yes >> i & 1)
                                         for i in range(len(probs)) if known >> i & 1)]
                    total = sum(v for _, v in compatible)
                    mass, scores = model.mass(known, yes)
                    for i in range(len(probs)):
                        expected = sum(v for w, v in compatible if w[i]) / total
                        self.assertEqual(Fraction(scores[i], mass), expected)

    def test_adaptive_plan_matches_independent_world_enumeration(self):
        from functools import lru_cache
        probs = [2600, 5700, 4100, 8100]
        groups = ['a', 'a', 'b', 'b']
        rho = 4200
        quota = 2
        model = Lineage(probs, groups, rho, quota)
        worlds = [(sum(v << i for i, v in enumerate(w)),
                   joint_probability(probs, groups, rho, w))
                  for w in product((0, 1), repeat=len(probs))]

        @lru_cache(None)
        def optimal(known, yes, horizon):
            compatible = [(w, p) for w, p in worlds if w & known == yes]
            if horizon == 0:
                scores = [sum(p for w, p in compatible if w >> i & 1)
                          for i in range(len(probs))]
                return sum(sorted(scores, reverse=True)[:quota])
            return max(optimal(known | (1 << i), yes, horizon - 1)
                       + optimal(known | (1 << i), yes | (1 << i), horizon - 1)
                       for i in range(len(probs)) if not known >> i & 1)

        denominator = D ** (len(probs) + len(set(groups)))
        for known, yes in ((0, 0), (1, 1), (2, 0)):
            for horizon in range(min(3, len(probs) - known.bit_count()) + 1):
                with self.subTest(known=known, yes=yes, horizon=horizon):
                    value, query = model.plan(known, yes, horizon)
                    self.assertEqual(Fraction(value, denominator), optimal(known, yes, horizon))
                    if horizon:
                        self.assertFalse(known >> query & 1)
                    else:
                        self.assertIsNone(query)


if __name__ == "__main__":
    unittest.main()
