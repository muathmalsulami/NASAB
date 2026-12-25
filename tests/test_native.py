import importlib.util
import random
import unittest

from nasab import Problem, brute
from nasab.report import report


@unittest.skipUnless(importlib.util.find_spec("highspy") and importlib.util.find_spec("ortools"),
                     "install requirements-solvers.txt for native backend checks")
class NativeTests(unittest.TestCase):
    def test_native_backends_against_enumeration(self):
        rng = random.Random(441)
        for case in range(80):
            n = rng.randint(2, 7)
            durations = [10, 8]
            worlds = []
            for _ in range(rng.randint(1, 3)):
                rows = []
                for i in range(n):
                    for _ in range(rng.randrange(3)):
                        e = rng.randrange(2)
                        a = rng.randrange(durations[e])
                        rows.append((i, e, a, rng.randint(a + 1, durations[e])))
                worlds.append(rows)
            p = Problem(
                [f"id{i}" for i in range(n)], durations, worlds, rng.randrange(n + 1),
                costs=[rng.randrange(5) for _ in range(n)],
                classes=[rng.choice("ab") for _ in range(n)],
                quotas={"a": (0, rng.randrange(n + 1))},
                groups=[rng.choice("xyz") for _ in range(n)], min_groups=rng.randrange(3),
                keep=[i for i in range(n) if rng.random() < .1],
                exclude=[i for i in range(n) if rng.random() < .1],
            )
            cap = rng.randrange(sum(durations) + 1) if rng.random() < .3 else None
            expected = brute(p, nominal_cap=cap)
            for backend in ("highs", "cp"):
                with self.subTest(case=case, backend=backend):
                    result = report(p, backend=backend, seconds=5, nominal_cap=cap)
                    if expected is None:
                        self.assertEqual(result["status"], "INFEASIBLE")
                    else:
                        self.assertEqual(result["status"], "OPTIMAL")
                        self.assertEqual(result["mask"], expected[1])


if __name__ == "__main__":
    unittest.main()
