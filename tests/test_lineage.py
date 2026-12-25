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


if __name__ == "__main__":
    unittest.main()
